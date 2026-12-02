import Foundation

enum DialogueLanguage: String, CaseIterable, Codable, Sendable {
    case english = "English"
    case mandarin = "普通话"

    var outputLimit: Int { self == .english ? 96 : 128 }

    var profiles: [String] {
        let shared = ["anomic", "broca", "wernicke", "global"]
        return self == .english ? shared : shared + ["conduction", "tcmotor"]
    }

    static func profileLabel(_ profile: String) -> String {
        profile == "tcmotor" ? "Transcortical motor" : profile.capitalized
    }

    func instruction(profile: String) -> String {
        if self == .english {
            return "You are taking the patient role in a fictional English conversation. Simulation profile: \(profile). Continue the visible conversation as the patient. Do not generate therapist turns or explain the simulation. Return only the patient's next utterance, without speaker labels or commentary."
        }
        return "你正在进行虚构的普通话患者对话模拟。模拟类型：\(profile)。请根据当前可见对话，用普通话继续患者的下一句发言。只输出患者说的话，不生成治疗师发言，不添加角色标签，也不解释模拟。"
    }
}

struct PersonaCard: Codable, Equatable, Identifiable, Sendable {
    let id: UUID
    var name: String
    var language: DialogueLanguage
    var profile: String
    var ageYears: Int?
    var monthsSinceOnset: Int?
    var background: String
    var speechStyle: String

    init(name: String = "", language: DialogueLanguage, profile: String,
         ageYears: Int? = nil, monthsSinceOnset: Int? = nil,
         background: String = "", speechStyle: String = "") {
        id = UUID()
        self.name = name
        self.language = language
        self.profile = profile
        self.ageYears = ageYears
        self.monthsSinceOnset = monthsSinceOnset
        self.background = background
        self.speechStyle = speechStyle
    }

    var displayName: String { ageYears.map { "\(name), \($0)" } ?? name }

    var isValid: Bool {
        !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty &&
        name.count <= 60 && background.count <= 320 && speechStyle.count <= 200 &&
        (ageYears ?? 0) >= 0 && (monthsSinceOnset ?? 0) >= 0 &&
        language.profiles.contains(profile)
    }
}

struct PersonaLibrary: Codable {
    private struct InvalidCard: LocalizedError {
        var errorDescription: String? { "Check the patient details before saving." }
    }

    private(set) var cards: [PersonaCard] = []
    private(set) var selectedID: UUID? = nil
    private(set) var isEnabled = false

    var selected: PersonaCard? { cards.first { $0.id == selectedID } }
    var active: PersonaCard? { isEnabled ? selected : nil }

    mutating func save(_ card: PersonaCard) throws {
        guard card.isValid else { throw InvalidCard() }
        var updated = card
        updated.name = card.name.trimmingCharacters(in: .whitespacesAndNewlines)
        updated.background = card.background.trimmingCharacters(in: .whitespacesAndNewlines)
        updated.speechStyle = card.speechStyle.trimmingCharacters(in: .whitespacesAndNewlines)
        if let index = cards.firstIndex(where: { $0.id == card.id }) {
            cards[index] = updated
        } else {
            cards.append(updated)
        }
        if selected == nil { select(updated.id) }
    }

    mutating func select(_ id: UUID?) {
        selectedID = cards.first { $0.id == id }?.id
        if selectedID == nil { isEnabled = false }
    }

    mutating func setEnabled(_ enabled: Bool) {
        isEnabled = enabled && selected != nil
    }

    static func load(from url: URL) throws -> Self {
        do {
            return try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        } catch CocoaError.fileReadNoSuchFile {
            return Self()
        }
    }

    func write(to url: URL) throws {
        try JSONEncoder().encode(self).write(to: url, options: .atomic)
    }
}
