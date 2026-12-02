import Foundation
import llama

struct DialogueTurn: Identifiable, Sendable {
    let id = UUID()
    let patient: Bool
    let text: String
}

enum InferenceError: LocalizedError {
    case model, context, tokenizer, decode, output, empty, busy, controls, contextFull

    var errorDescription: String? {
        switch self {
        case .model: return "Could not load the GGUF model."
        case .context: return "Could not create the model context."
        case .tokenizer: return "Could not tokenize the dialogue."
        case .decode: return "The model could not continue the dialogue."
        case .output: return "Could not decode the model’s response."
        case .empty: return "The model returned an empty reply."
        case .busy: return "A reply is already being generated."
        case .controls: return "Remove model control markers from your message."
        case .contextFull: return "This message is too long for the local model. Shorten it and try again."
        }
    }
}

actor GemmaEngine {
    private let model: OpaquePointer
    private let context: OpaquePointer
    private let vocab: OpaquePointer
    private var generating = false
    private static let backend: Void = { llama_backend_init() }()

    init(url: URL) throws {
        _ = Self.backend
        var modelParameters = llama_model_default_params()
        #if targetEnvironment(simulator)
        modelParameters.n_gpu_layers = 0
        #else
        modelParameters.n_gpu_layers = 999
        #endif
        guard let model = llama_model_load_from_file(url.path, modelParameters) else {
            throw InferenceError.model
        }
        var parameters = llama_context_default_params()
        parameters.n_ctx = 2048
        parameters.n_batch = 256
        parameters.n_ubatch = 256
        let threads = Int32(max(1, min(4, ProcessInfo.processInfo.activeProcessorCount - 1)))
        parameters.n_threads = threads
        parameters.n_threads_batch = threads
        guard let context = llama_init_from_model(model, parameters),
              let vocab = llama_model_get_vocab(model) else {
            llama_model_free(model)
            throw InferenceError.context
        }
        self.model = model
        self.context = context
        self.vocab = vocab
    }

    deinit {
        llama_free(context)
        llama_model_free(model)
    }

    static let markers = ["<bos>", "<eos>", "<pad>", "<|turn>", "<turn|>", "<|channel>",
                          "<channel|>", "<|think|>", "<|tool", "<tool", "<|image", "<|audio", "<|video"]

    func generate(
        language defaultLanguage: DialogueLanguage, profile defaultProfile: String, turns: [DialogueTurn],
        persona: PersonaCard? = nil,
        onText: @Sendable (String) async -> Void
    ) async throws -> String {
        guard !generating else { throw InferenceError.busy }
        generating = true
        defer { generating = false }

        guard let last = turns.last, !last.patient,
              !Self.markers.contains(where: { last.text.contains($0) }) else { throw InferenceError.controls }
        let language = persona?.language ?? defaultLanguage
        let profile = persona?.profile ?? defaultProfile
        var visible = turns
        var tokens: [llama_token]
        repeat {
            tokens = try tokenize(prompt(language: language, profile: profile, turns: visible, persona: persona))
            if tokens.count + language.outputLimit <= Int(llama_n_ctx(context)) { break }
            guard visible.count > 2 else { throw InferenceError.contextFull }
            visible.removeFirst(2)
        } while true

        llama_memory_clear(llama_get_memory(context), false)
        for offset in stride(from: 0, to: tokens.count, by: 256) {
            try Task.checkCancellation()
            var chunk = Array(tokens[offset..<min(offset + 256, tokens.count)])
            try decode(&chunk)
        }

        guard let sampler = llama_sampler_init_greedy() else { throw InferenceError.context }
        defer { llama_sampler_free(sampler) }
        var output: [llama_token] = []
        var displayed = ""
        for _ in 0..<language.outputLimit {
            try Task.checkCancellation()
            let token = llama_sampler_sample(sampler, context, -1)
            if llama_vocab_is_eog(vocab, token) { break }
            output.append(token)
            if let text = try detokenize(output), text != displayed {
                displayed = text
                await onText(text)
            }
            var next = [token]
            try decode(&next)
        }
        let final = (try detokenize(output) ?? displayed).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !final.isEmpty else { throw InferenceError.empty }
        return final
    }

    private func prompt(language: DialogueLanguage, profile: String, turns: [DialogueTurn],
                        persona: PersonaCard?) -> String {
        var instruction = language.instruction(profile: profile)
        if let persona {
            let name = Self.withoutControlMarkers(persona.name)
            let background = Self.withoutControlMarkers(persona.background)
            let speechStyle = Self.withoutControlMarkers(persona.speechStyle)
            if language == .english {
                instruction += "\nUse the following fictional character details consistently. Bring them up only when relevant.\nPatient name: \(name)"
                if let age = persona.ageYears { instruction += "\nAge in years: \(age)" }
                if let months = persona.monthsSinceOnset { instruction += "\nMonths since onset: \(months)" }
                if !background.isEmpty { instruction += "\nBackground: \(background)" }
                if !speechStyle.isEmpty { instruction += "\nSpeech style: \(speechStyle)" }
            } else {
                instruction += "\n请在对话中保持以下虚构人物设定一致，只在相关时提到这些信息。\n患者称呼：\(name)"
                if let age = persona.ageYears { instruction += "\n年龄：\(age) 岁" }
                if let months = persona.monthsSinceOnset { instruction += "\n距发病时间：\(months) 个月" }
                if !background.isEmpty { instruction += "\n人物背景：\(background)" }
                if !speechStyle.isEmpty { instruction += "\n表达特点：\(speechStyle)" }
            }
        }
        var text = "<bos><|turn>system\n\(instruction)<turn|>\n"
        for turn in turns {
            let role = turn.patient ? "model" : "user"
            let trimmed = turn.text.trimmingCharacters(in: .whitespacesAndNewlines)
            let content = turn.patient ? Self.withoutControlMarkers(trimmed) : trimmed
            text += "<|turn>\(role)\n\(content)<turn|>\n"
        }
        return text + "<|turn>model\n"
    }

    private static func withoutControlMarkers(_ text: String) -> String {
        var result = text
        for marker in markers { result = result.replacingOccurrences(of: marker, with: "") }
        return result
    }

    private func tokenize(_ text: String) throws -> [llama_token] {
        let size = Int32(text.utf8.count)
        return try text.withCString { source in
            let needed = llama_tokenize(vocab, source, size, nil, 0, false, true)
            guard needed < 0, needed != .min else { throw InferenceError.tokenizer }
            var tokens = [llama_token](repeating: 0, count: Int(-needed))
            let count = llama_tokenize(vocab, source, size, &tokens, -needed, false, true)
            guard count > 0 else { throw InferenceError.tokenizer }
            return Array(tokens.prefix(Int(count)))
        }
    }

    private func decode(_ tokens: inout [llama_token]) throws {
        let result = tokens.withUnsafeMutableBufferPointer { buffer in
            llama_decode(context, llama_batch_get_one(buffer.baseAddress, Int32(buffer.count)))
        }
        guard result == 0 else { throw InferenceError.decode }
    }

    private func detokenize(_ tokens: [llama_token]) throws -> String? {
        guard !tokens.isEmpty else { return "" }
        var buffer = [CChar](repeating: 0, count: max(256, tokens.count * 16))
        var count = llama_detokenize(vocab, tokens, Int32(tokens.count), &buffer, Int32(buffer.count), true, false)
        if count < 0 && count != .min {
            buffer = [CChar](repeating: 0, count: Int(-count))
            count = llama_detokenize(vocab, tokens, Int32(tokens.count), &buffer, Int32(buffer.count), true, false)
        }
        guard count >= 0 else { throw InferenceError.output }
        return String(bytes: buffer.prefix(Int(count)).map { UInt8(bitPattern: $0) }, encoding: .utf8)
    }
}
