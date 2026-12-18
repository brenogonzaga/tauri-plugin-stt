import XCTest
@testable import SttCore

final class SpeechVocabularyTests: XCTestCase {

    /// Rust's `PermissionStatus` enum accepts exactly these three. A
    /// fourth value (an earlier build emitted "permanently_denied") makes
    /// `run_mobile_plugin` fail to deserialise the whole response.
    func testPermissionVocabularyIsExactlyTheThreeSharedStates() {
        let emitted = Set(SpeechVocabulary.PermissionStatus.allCases.map(\.rawValue))
        XCTAssertEqual(emitted, ["granted", "denied", "unknown"])
    }

    func testMicrophoneStatusCoversEveryRecordPermission() {
        XCTAssertEqual(
            SpeechVocabulary.microphoneStatus(
                recordPermissionRawValue: SpeechVocabulary.AVRecordPermission.granted),
            .granted)
        XCTAssertEqual(
            SpeechVocabulary.microphoneStatus(
                recordPermissionRawValue: SpeechVocabulary.AVRecordPermission.denied),
            .denied)
        XCTAssertEqual(
            SpeechVocabulary.microphoneStatus(
                recordPermissionRawValue: SpeechVocabulary.AVRecordPermission.undetermined),
            .unknown)
    }

    /// An unrecognised raw value must degrade to `unknown`, never crash
    /// and never be mistaken for `granted`.
    func testUnknownRawValuesAreNotTreatedAsGranted() {
        XCTAssertEqual(SpeechVocabulary.microphoneStatus(recordPermissionRawValue: 0), .unknown)
        XCTAssertEqual(SpeechVocabulary.speechStatus(authorizationRawValue: 99), .unknown)
        XCTAssertEqual(SpeechVocabulary.speechStatus(authorizationRawValue: -1), .unknown)
    }

    func testSpeechStatusCoversEveryAuthorizationCase() {
        XCTAssertEqual(
            SpeechVocabulary.speechStatus(
                authorizationRawValue: SpeechVocabulary.SFAuthorization.authorized),
            .granted)
        XCTAssertEqual(
            SpeechVocabulary.speechStatus(
                authorizationRawValue: SpeechVocabulary.SFAuthorization.notDetermined),
            .unknown)
    }

    /// `restricted` (parental controls / MDM) is not recoverable in-app,
    /// so it must read as denied rather than as "ask again".
    func testRestrictedSpeechIsDeniedNotUnknown() {
        XCTAssertEqual(
            SpeechVocabulary.speechStatus(
                authorizationRawValue: SpeechVocabulary.SFAuthorization.restricted),
            .denied)
        XCTAssertEqual(
            SpeechVocabulary.speechStatus(
                authorizationRawValue: SpeechVocabulary.SFAuthorization.denied),
            .denied)
    }

    func testTaskErrorsMapToTheSharedVocabulary() {
        let expected: [(String, Int, SpeechVocabulary.ErrorCode)] = [
            ("kAFAssistantErrorDomain", 1110, .noSpeech),
            ("kAFAssistantErrorDomain", 1700, .speechPermissionDenied),
            ("kAFAssistantErrorDomain", 203, .recognitionFailed),
            ("kLSRErrorDomain", 102, .languageNotSupported),
            ("kLSRErrorDomain", 201, .notAvailable),
            ("kLSRErrorDomain", 300, .notAvailable),
            ("kLSRErrorDomain", 301, .cancelled),
            (NSURLErrorDomain, NSURLErrorNotConnectedToInternet, .networkError),
            ("SomeOtherDomain", 1110, .recognitionFailed),
        ]
        for (domain, code, meaning) in expected {
            XCTAssertEqual(
                SpeechVocabulary.errorCode(for: NSError(domain: domain, code: code)), meaning,
                "\(domain) \(code)")
        }
    }

    /// Mirrors the `SttErrorCode` union in guest-js/index.ts.
    func testErrorCodesAreScreamingSnakeCase() {
        for code in SpeechVocabulary.ErrorCode.allCases {
            XCTAssertEqual(
                code.rawValue, code.rawValue.uppercased(),
                "\(code.rawValue) must be SCREAMING_SNAKE_CASE")
            XCTAssertFalse(code.rawValue.contains(" "), "\(code.rawValue) must not contain spaces")
        }
    }

    func testErrorCodesAreUnique() {
        let raws = SpeechVocabulary.ErrorCode.allCases.map(\.rawValue)
        XCTAssertEqual(Set(raws).count, raws.count)
    }
}
