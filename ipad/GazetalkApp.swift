import SwiftUI
import UniformTypeIdentifiers

@main
struct GazetalkApp: App {
    var body: some Scene {
        WindowGroup { SimulatorView() }
    }
}

@MainActor
final class SimulatorState: ObservableObject {
    @Published var language: DialogueLanguage = .english
    @Published var profile = "anomic"
    @Published var input = ""
    @Published var turns: [DialogueTurn] = []
    @Published var draft = ""
    @Published var error: String?
    @Published var loading = false
    @Published var running = false
    @Published private(set) var modelReady = false
    @Published private(set) var personaLibrary: PersonaLibrary?
    @Published private(set) var personaError: String?
    private var engine: GemmaEngine?
    private var replyTask: Task<Void, Never>?
    private var attemptedRestore = false

    private var modelURL: URL {
        URL.applicationSupportDirectory.appendingPathComponent("gazetalk-model.gguf")
    }

    private var personasURL: URL {
        URL.applicationSupportDirectory.appendingPathComponent("gazetalk-personas.json")
    }

    func restore() {
        guard !attemptedRestore else { return }
        attemptedRestore = true
        do {
            try Self.prepareModelDirectory(modelURL.deletingLastPathComponent())
        } catch {
            self.error = error.localizedDescription
            personaError = "Could not open Persona Cards. " + error.localizedDescription
            return
        }
        do {
            personaLibrary = try PersonaLibrary.load(from: personasURL)
        } catch {
            personaError = "Could not open Persona Cards. " + error.localizedDescription
        }
        if FileManager.default.fileExists(atPath: modelURL.path) { open(source: nil) }
    }

    func savePersona(_ card: PersonaCard) -> Bool {
        updatePersonas { try $0.save(card) }
    }

    func selectPersona(_ id: UUID?) {
        updatePersonas { $0.select(id) }
    }

    func setPersonaEnabled(_ enabled: Bool) {
        updatePersonas { $0.setEnabled(enabled) }
    }

    @discardableResult
    private func updatePersonas(_ update: (inout PersonaLibrary) throws -> Void) -> Bool {
        guard var updated = personaLibrary else { return false }
        do {
            try update(&updated)
            try updated.write(to: personasURL)
            if updated.active != personaLibrary?.active { clear() }
            personaLibrary = updated
            personaError = nil
            return true
        } catch {
            personaError = "Could not save Persona Cards. " + error.localizedDescription
            return false
        }
    }

    private nonisolated static func prepareModelDirectory(_ directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var folder = directory
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try folder.setResourceValues(values)
    }

    func importModel(_ result: Result<URL, Error>) {
        switch result {
        case .success(let url): open(source: url)
        case .failure(let failure): error = failure.localizedDescription
        }
    }

    private func open(source: URL?) {
        guard !running && !loading else { return }
        loading = true
        error = nil
        let destination = modelURL
        engine = nil
        modelReady = false
        Task {
            do {
                engine = try await Task.detached(priority: .userInitiated) {
                    if let source {
                        let scoped = source.startAccessingSecurityScopedResource()
                        defer { if scoped { source.stopAccessingSecurityScopedResource() } }
                        let files = FileManager.default
                        let directory = destination.deletingLastPathComponent()
                        try Self.prepareModelDirectory(directory)
                        let incoming = directory.appendingPathComponent(UUID().uuidString + ".gguf")
                        defer { try? files.removeItem(at: incoming) }
                        try files.copyItem(at: source, to: incoming)
                        let loaded = try GemmaEngine(url: incoming)
                        if files.fileExists(atPath: destination.path) {
                            _ = try files.replaceItemAt(destination, withItemAt: incoming)
                        } else {
                            try files.moveItem(at: incoming, to: destination)
                        }
                        return loaded
                    }
                    return try GemmaEngine(url: destination)
                }.value
                modelReady = true
                clear()
                loading = false
            } catch {
                self.error = error.localizedDescription
                loading = false
            }
        }
    }

    func clear() {
        guard !running else { return }
        turns = []
        draft = ""
        error = nil
    }

    func stop() { replyTask?.cancel() }

    func send() {
        guard let engine, !loading, !running else { return }
        let question = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !question.isEmpty else { return }
        input = ""
        draft = ""
        error = nil
        running = true
        turns.append(DialogueTurn(patient: false, text: question))
        let messages = turns
        let selectedLanguage = language
        let selectedProfile = profile
        let persona = personaLibrary?.active
        replyTask = Task {
            defer {
                draft = ""
                running = false
                replyTask = nil
            }
            do {
                let reply = try await engine.generate(
                    language: selectedLanguage, profile: selectedProfile, turns: messages, persona: persona
                ) { text in
                    await MainActor.run { self.draft = text }
                }
                try Task.checkCancellation()
                turns.append(DialogueTurn(patient: true, text: reply))
            } catch {
                if let last = turns.last, !last.patient { turns.removeLast() }
                input = question
                if !(error is CancellationError) { self.error = error.localizedDescription }
            }
        }
    }
}

struct SimulatorView: View {
    @StateObject private var state = SimulatorState()
    @State private var importing = false
    @State private var showingPersonas = false
    private var ggufType: UTType { UTType(filenameExtension: "gguf") ?? .data }

    var body: some View {
        NavigationStack {
            VStack(spacing: 12) {
                settings
                if let error = state.error {
                    Text(error).font(.footnote).foregroundStyle(.red)
                        .accessibilityLabel("Error. " + error)
                }
                transcript
                composer
            }
            .padding()
            .navigationTitle("Gazetalk Patient Simulator")
            .toolbar {
                Button("Clear", action: state.clear)
                    .disabled(state.running || state.loading || state.turns.isEmpty)
                Button("Import GGUF") { importing = true }
                    .disabled(state.running || state.loading)
            }
            .fileImporter(isPresented: $importing, allowedContentTypes: [ggufType], onCompletion: state.importModel)
            .sheet(isPresented: $showingPersonas) { PersonaCardsView(state: state) }
            .task { state.restore() }
        }
    }

    private var settings: some View {
        VStack(alignment: .leading, spacing: 8) {
            ViewThatFits {
                HStack { selectors }
                VStack(alignment: .leading) { selectors }
            }
            Button {
                showingPersonas = true
            } label: {
                Label("Persona Cards", systemImage: "person.crop.rectangle")
                Text(state.personaLibrary?.active?.displayName ?? "Off")
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            .buttonStyle(.bordered)
            .disabled(state.running || state.loading)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var selectors: some View {
        Group {
            if let persona = state.personaLibrary?.active {
                Text("\(persona.language.rawValue) · \(DialogueLanguage.profileLabel(persona.profile))")
                    .foregroundStyle(.secondary)
            } else {
                Picker("Language", selection: $state.language) {
                    ForEach(DialogueLanguage.allCases, id: \.self) { language in
                        Text(language.rawValue).tag(language)
                    }
                }
                .onChange(of: state.language) { _, language in
                    if !language.profiles.contains(state.profile) { state.profile = "anomic" }
                    state.clear()
                }
                Picker("Profile", selection: $state.profile) {
                    ForEach(state.language.profiles, id: \.self) { profile in
                        Text(DialogueLanguage.profileLabel(profile)).tag(profile)
                    }
                }
                .onChange(of: state.profile) { _, _ in state.clear() }
            }
            if state.loading {
                ProgressView("Loading model")
            } else if state.modelReady {
                Label("Local model ready", systemImage: "checkmark.circle")
                    .foregroundStyle(.secondary)
            }
        }
        .disabled(state.running || state.loading)
    }

    private var transcript: some View {
        ScrollViewReader { scroll in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 16) {
                    if state.turns.isEmpty && !state.modelReady && !state.loading {
                        ContentUnavailableView("Import the bilingual model", systemImage: "doc",
                                               description: Text("Select the exported Q4_K_M GGUF from Files."))
                    }
                    ForEach(state.turns) { turn in
                        reply(text: turn.text, patient: turn.patient)
                    }
                    if state.running {
                        if state.draft.isEmpty {
                            ProgressView("Generating")
                        } else {
                            reply(text: state.draft, patient: true)
                        }
                    }
                    Color.clear.frame(height: 1).id("bottom")
                }
                .padding(.vertical, 8)
            }
            .onChange(of: state.turns.count) { _, _ in scroll.scrollTo("bottom", anchor: .bottom) }
            .onChange(of: state.draft) { _, _ in scroll.scrollTo("bottom", anchor: .bottom) }
        }
    }

    private func reply(text: String, patient: Bool) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(patient ? "Simulated patient" : "Therapist")
                .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            Text(text).textSelection(.enabled)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(patient ? Color.accentColor.opacity(0.12) : Color.secondary.opacity(0.09),
                    in: RoundedRectangle(cornerRadius: 10))
    }

    private var composer: some View {
        HStack(alignment: .bottom) {
            TextField("Therapist message", text: $state.input, axis: .vertical)
                .lineLimit(1...5).textFieldStyle(.roundedBorder)
                .disabled(!state.modelReady || state.loading || state.running)
            if state.running {
                Button("Stop", action: state.stop).buttonStyle(.bordered)
            } else {
                Button("Send", action: state.send).buttonStyle(.borderedProminent)
                    .disabled(!state.modelReady || state.loading ||
                              state.input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
    }
}

private struct PersonaCardsView: View {
    @ObservedObject var state: SimulatorState
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                if let library = state.personaLibrary {
                    Section {
                        Toggle("Use Persona Card", isOn: Binding(
                            get: { state.personaLibrary?.active != nil },
                            set: state.setPersonaEnabled
                        ))
                        .disabled(library.selected == nil)
                        if !library.cards.isEmpty {
                            Picker("Selected Persona", selection: Binding(
                                get: { state.personaLibrary?.selectedID },
                                set: state.selectPersona
                            )) {
                                if library.selected == nil { Text("Select a card").tag(nil as UUID?) }
                                ForEach(library.cards) { card in
                                    Text(card.displayName).tag(Optional(card.id))
                                }
                            }
                        }
                    } footer: {
                        Text("Changing the active persona starts a new conversation.")
                    }
                    Section("Saved cards") {
                        ForEach(library.cards) { card in
                            NavigationLink {
                                PersonaEditor(state: state, card: card, title: "Edit Persona Card")
                            } label: {
                                VStack(alignment: .leading) {
                                    Text(card.displayName)
                                    Text("\(card.language.rawValue) · \(DialogueLanguage.profileLabel(card.profile))")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                    if let months = card.monthsSinceOnset {
                                        Text("\(months) \(months == 1 ? "month" : "months") since onset")
                                            .font(.caption)
                                            .foregroundStyle(.secondary)
                                    }
                                }
                            }
                        }
                        NavigationLink {
                            PersonaEditor(state: state,
                                          card: PersonaCard(language: state.language, profile: state.profile),
                                          title: "New Persona Card")
                        } label: {
                            Label("New Persona Card", systemImage: "plus")
                        }
                    }
                }
                if let error = state.personaError {
                    Text(error).foregroundStyle(.red)
                }
            }
            .navigationTitle("Persona Cards")
            .toolbar { Button("Done") { dismiss() } }
        }
    }
}

private struct PersonaEditor: View {
    @ObservedObject var state: SimulatorState
    @Environment(\.dismiss) private var dismiss
    @State private var card: PersonaCard
    @State private var ageText: String
    @State private var onsetText: String
    let title: String

    init(state: SimulatorState, card: PersonaCard, title: String) {
        self.state = state
        self.title = title
        _card = State(initialValue: card)
        _ageText = State(initialValue: card.ageYears.map { String($0) } ?? "")
        _onsetText = State(initialValue: card.monthsSinceOnset.map { String($0) } ?? "")
    }

    private var editedCard: PersonaCard? {
        let age = ageText.trimmingCharacters(in: .whitespacesAndNewlines)
        let months = onsetText.trimmingCharacters(in: .whitespacesAndNewlines)
        var edited = card
        edited.ageYears = Int(age)
        edited.monthsSinceOnset = Int(months)
        guard age.isEmpty || (edited.ageYears ?? -1) >= 0,
              months.isEmpty || (edited.monthsSinceOnset ?? -1) >= 0 else { return nil }
        return edited
    }

    var body: some View {
        Form {
            Section {
                LabeledContent("Name") {
                    TextField("Required", text: $card.name)
                        .multilineTextAlignment(.trailing)
                        .accessibilityLabel("Name")
                }
                LabeledContent("Age (years)") {
                    TextField("Optional", text: $ageText)
                        .keyboardType(.numberPad)
                        .multilineTextAlignment(.trailing)
                        .accessibilityLabel("Age in years")
                }
                LabeledContent("Time since onset (months)") {
                    TextField("Optional", text: $onsetText)
                        .keyboardType(.numberPad)
                        .multilineTextAlignment(.trailing)
                        .accessibilityLabel("Time since onset in months")
                }
                Picker("Language", selection: $card.language) {
                    ForEach(DialogueLanguage.allCases, id: \.self) { language in
                        Text(language.rawValue).tag(language)
                    }
                }
                .onChange(of: card.language) { _, language in
                    if !language.profiles.contains(card.profile) { card.profile = "anomic" }
                }
                Picker("Aphasia profile", selection: $card.profile) {
                    ForEach(card.language.profiles, id: \.self) { profile in
                        Text(DialogueLanguage.profileLabel(profile)).tag(profile)
                    }
                }
            } header: {
                Text("Fictional patient")
            } footer: {
                if editedCard == nil {
                    Text("Enter whole years or months, or leave the field blank.")
                }
            }
            Section {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Background")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .accessibilityHidden(true)
                    TextField("Optional", text: $card.background, axis: .vertical)
                        .lineLimit(2...5)
                        .accessibilityLabel("Background")
                }
                VStack(alignment: .leading, spacing: 6) {
                    Text("Speech style")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .accessibilityHidden(true)
                    TextField("Optional", text: $card.speechStyle, axis: .vertical)
                        .lineLimit(2...4)
                        .accessibilityLabel("Speech style")
                }
            } footer: {
                if card.name.count > 60 || card.background.count > 320 || card.speechStyle.count > 200 {
                    Text("Use up to 60 characters for the name, 320 for background, and 200 for speech style.")
                }
            }
            if let error = state.personaError {
                Text(error).foregroundStyle(.red)
            }
        }
        .navigationTitle(title)
        .toolbar {
            Button("Save") {
                if let editedCard, state.savePersona(editedCard) { dismiss() }
            }
            .disabled(editedCard?.isValid != true)
        }
    }
}
