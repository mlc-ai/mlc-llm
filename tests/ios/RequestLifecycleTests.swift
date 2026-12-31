import Foundation
import MLCEngineObjC

// Test only Swift request bookkeeping, using the real SDK source and an
// Objective-C test double for the native engine. No model/Metal is needed.
extension MLCEngine.EngineState {
    func pendingRequestCount() -> Int {
        let map = Mirror(reflecting: self).children.first { $0.label == "requestStateMap" }!
        return Mirror(reflecting: map.value).children.count
    }
}

struct TestFailure: Error, CustomStringConvertible {
    let description: String
}

func check(_ condition: Bool, _ message: String) throws {
    if !condition {
        throw TestFailure(description: message)
    }
}

func eventually(_ condition: () async -> Bool) async -> Bool {
    for _ in 0..<200 {
        if await condition() { return true }
        try? await Task.sleep(nanoseconds: 10_000_000)
    }
    return false
}

func collect(_ stream: AsyncStream<ChatCompletionStreamResponse>) async throws -> [ChatCompletionStreamResponse] {
    // A missing terminal event should fail rather than leave the test hanging.
    try await withThrowingTaskGroup(of: [ChatCompletionStreamResponse].self) { group in
        group.addTask {
            var result = [ChatCompletionStreamResponse]()
            for await item in stream { result.append(item) }
            return result
        }
        group.addTask {
            try await Task.sleep(nanoseconds: 10_000_000_000)
            throw TestFailure(description: "Stream did not terminate")
        }
        defer { group.cancelAll() }
        return try await group.next()!
    }
}

actor SeenText {
    var chunks = [String]()
    func append(_ text: String) { chunks.append(text) }
    var count: Int { chunks.count }
}

@main struct RequestLifecycleTests {
    static func emit(_ ffi: JSONFFIEngine, _ responses: [ChatCompletionStreamResponse]) {
        let data = try! JSONEncoder().encode(responses)
        ffi.emit(String(decoding: data, as: UTF8.self))
    }

    static func delta(_ id: String, _ text: String) -> ChatCompletionStreamResponse {
        .init(
            id: id,
            choices: [.init(index: 0, delta: .init(role: .assistant, content: text))],
            system_fingerprint: ""
        )
    }

    static func usage(_ id: String) -> ChatCompletionStreamResponse {
        .init(id: id, system_fingerprint: "", usage: .init(prompt_tokens: 1, completion_tokens: 1, total_tokens: 2, extra: nil))
    }

    static func text(_ response: ChatCompletionStreamResponse) -> String {
        response.choices.first?.delta.content?.asText() ?? ""
    }

    static func state(_ engine: MLCEngine) -> MLCEngine.EngineState {
        Mirror(reflecting: engine).children.first { $0.label == "state" }!.value as! MLCEngine.EngineState
    }

    static func create(_ engine: MLCEngine, includeUsage: Bool? = nil) async -> AsyncStream<ChatCompletionStreamResponse> {
        await engine.chat.completions.create(
            messages: [.init(role: .user, content: "hello")],
            stream_options: includeUsage.map { .init(include_usage: $0) }
        )
    }

    static func cancelAndIsolate() async throws {
        let engine = MLCEngine()
        let ffi = JSONFFIEngine.lastCreated()!
        let state = state(engine)
        let a = await create(engine)
        let b = await create(engine, includeUsage: true)
        let ids = ffi.requestIDs()!
        try check(await state.pendingRequestCount() == 2, "Both streams should be registered")
        let reader = Task { for await _ in a {} }
        reader.cancel()
        reader.cancel()
        await reader.value
        try check(await eventually { ffi.abortIDs() == [ids[0]] }, "Cancellation should forward one abort")
        try check(await state.pendingRequestCount() == 1, "Cancelled request retained or unrelated request removed")

        // Include a late callback for the cancelled request in the native batch.
        emit(ffi, [delta(ids[0], "late"), delta(ids[1], "first")])
        emit(ffi, [delta(ids[1], "second"), usage(ids[1])])
        emit(ffi, [usage(ids[1]), delta(ids[1], "too late")])
        let responses = try await collect(b)
        try check(responses.map(text) == ["first", "second", ""], "Other stream data reordered or duplicated")
        try check(responses.last?.usage != nil, "Requested usage missing")
        try check(await state.pendingRequestCount() == 0, "Natural completion did not remove request")
        try check(ffi.abortIDs() == [ids[0]], "Natural completion should not abort")
        print("PASS: cancellation, repeat cancellation, another request and late callbacks")
    }

    static func orderedCallbackBatches() async throws {
        let engine = MLCEngine()
        let ffi = JSONFFIEngine.lastCreated()!
        let state = state(engine)
        let a = await create(engine, includeUsage: true)
        let b = await create(engine, includeUsage: false)
        let ids = ffi.requestIDs()!
        let expected = (0..<5_000).map(String.init)
        // As in the real native background stream-back loop, call from a
        // single background queue, not from EngineState's actor.
        let callbackThread = BackgroundWorker {
            for value in expected {
                emit(ffi, [delta(ids[0], value), delta(ids[1], value)])
            }
            emit(ffi, [usage(ids[1]), usage(ids[0])])
            emit(ffi, [usage(ids[0]), delta(ids[1], "late")])
        }
        callbackThread.start()
        async let aResult = collect(a)
        async let bResult = collect(b)
        let (aResponses, bResponses) = try await (aResult, bResult)
        try check(aResponses.map(text) == expected + [""], "Native callback order changed with usage")
        try check(bResponses.map(text) == expected, "Native callback order changed without usage")
        try check(aResponses.last?.usage != nil && bResponses.allSatisfy { $0.usage == nil }, "Usage policy changed")
        try check(await state.pendingRequestCount() == 0, "Completed requests retained")
        try check(ffi.abortIDs()!.isEmpty, "Completed streams should not abort")
        print("PASS: 10,000 interleaved chunks, callback batch ordering, usage options, duplicate terminal")
    }

    static func cancelAfterPartial() async throws {
        let engine = MLCEngine()
        let ffi = JSONFFIEngine.lastCreated()!
        let state = state(engine)
        let stream = await create(engine)
        let id = ffi.requestIDs()!.first!
        let seen = SeenText()
        let reader = Task {
            for await response in stream {
                await seen.append(text(response))
            }
        }
        emit(ffi, [delta(id, "first")])
        try check(await eventually { await seen.count == 1 }, "Initial partial response not received")
        reader.cancel()
        await reader.value
        try check(await eventually { ffi.abortIDs() == [id] }, "Partial request not aborted")
        try check(await state.pendingRequestCount() == 0, "Cancelled partial request retained")
        emit(ffi, [delta(id, "late"), usage(id)])
        let next = await create(engine)
        let nextID = ffi.requestIDs()!.last!
        emit(ffi, [delta(nextID, "new"), usage(nextID)])
        let responses = try await collect(next)
        try check(responses.map(text) == ["new"], "New request should not receive stale tokens or default usage")
        try check(await state.pendingRequestCount() == 0, "New request retained")
        try check(ffi.abortIDs() == [id], "New request should not abort")
        print("PASS: cancellation after partial output, late terminal, subsequent request")
    }

    static func concurrentCancellation() async throws {
        let engine = MLCEngine()
        let ffi = JSONFFIEngine.lastCreated()!
        let state = state(engine)
        let survivor = await create(engine)
        let survivorID = ffi.requestIDs()!.first!
        var readers = [Task<Void, Never>]()
        for _ in 0..<32 {
            let stream = await create(engine)
            readers.append(Task { for await _ in stream {} })
        }
        let expected = Set(ffi.requestIDs()!.dropFirst())
        try check(expected.count == 32, "Concurrent requests reused an ID")
        for reader in readers { reader.cancel() }
        for reader in readers { await reader.value }
        try check(await eventually { Set(ffi.abortIDs()!) == expected }, "Concurrent cancellations lost native aborts")
        try check(ffi.abortIDs()!.count == expected.count, "Concurrent cancellations repeated native aborts")
        try check(await state.pendingRequestCount() == 1, "Cancelled requests retained or survivor removed")
        emit(ffi, [delta(survivorID, "survived"), usage(survivorID)])
        let responses = try await collect(survivor)
        try check(responses.map(text) == ["survived"], "Concurrent cancellation corrupted survivor")
        try check(await state.pendingRequestCount() == 0, "Final request retained")
        print("PASS: 32 concurrent cancellation cleanups and independent survivor")
    }

    static func breakAndCompletedCancellation() async throws {
        let engine = MLCEngine()
        let ffi = JSONFFIEngine.lastCreated()!
        let state = state(engine)
        // Same for-await early-exit form as the sample MLCChat client.
        let reader = Task {
            for await _ in await create(engine) { break }
        }
        try check(await eventually { ffi.requestIDs()!.count == 1 }, "Request was not submitted")
        let id = ffi.requestIDs()!.first!
        emit(ffi, [delta(id, "first")])
        await reader.value
        try check(await eventually { ffi.abortIDs() == [id] }, "Early loop exit did not abort")
        try check(await state.pendingRequestCount() == 0, "Early loop exit retained request")

        let completed = await create(engine)
        let completedID = ffi.requestIDs()!.last!
        emit(ffi, [delta(completedID, "done"), usage(completedID)])
        try check(await eventually { await state.pendingRequestCount() == 0 }, "Natural terminal not processed")
        let lateReader = Task { for await _ in completed {} }
        lateReader.cancel()
        await lateReader.value
        try check(ffi.abortIDs() == [id], "Cancelling after natural terminal aborted a completed request")
        print("PASS: early loop exit and cancellation after natural terminal")
    }

    static func cancelledBeforeCreate() async throws {
        let engine = MLCEngine()
        let ffi = JSONFFIEngine.lastCreated()!
        let state = state(engine)
        let reader = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            var count = 0
            for await _ in await create(engine) { count += 1 }
            return count
        }
        try check(await reader.value == 0, "Already cancelled task received a response")
        try check(ffi.requestIDs()!.isEmpty, "Already cancelled task submitted a native request")
        try check(ffi.abortIDs()!.isEmpty, "Already cancelled task forwarded an unnecessary abort")
        try check(await state.pendingRequestCount() == 0, "Already cancelled task retained a request")
        print("PASS: cancellation before submission")
    }

    static func lifecycleAndStaleCallbacks() async throws {
        let engine = MLCEngine()
        let ffi = JSONFFIEngine.lastCreated()!
        let state = state(engine)
        let old = await create(engine)
        let id = ffi.requestIDs()!.last!
        let reader = Task { for await _ in old {} }
        reader.cancel()
        // These test-double methods are no-ops; manually drive a late terminal
        // from the old model around the real Swift lifecycle API calls.
        await engine.reset()
        await engine.unload()
        await engine.reload(modelPath: "/fake-model", modelLib: "fake")
        await reader.value
        try check(await eventually { ffi.abortIDs() == [id] }, "Old request not aborted across lifecycle calls")
        let next = await create(engine)
        let nextID = ffi.requestIDs()!.last!
        try check(nextID != id, "Request IDs reused across model reload")
        emit(ffi, [delta(id, "stale"), usage(id), delta(nextID, "fresh"), usage(nextID)])
        let responses = try await collect(next)
        try check(responses.map(text) == ["fresh"], "Stale model response affected new request")
        try check(await state.pendingRequestCount() == 0, "Lifecycle test retained requests")
        try check(ffi.abortIDs() == [id], "Lifecycle test aborted unrelated request")
        print("PASS: Swift reset/unload/reload entry points with simulated stale callbacks")
    }

    static func inlineErrorAndOtherStream() async throws {
        let engine = MLCEngine()
        let ffi = JSONFFIEngine.lastCreated()!
        let state = state(engine)
        let normal = await create(engine)
        let normalID = ffi.requestIDs()!.first!
        let callbackThread = BackgroundWorker {
            emit(ffi, [delta(normalID, "first")])
        }
        callbackThread.start()
        ffi.failNextRequest()
        let failed = await create(engine, includeUsage: true)
        let failedID = ffi.requestIDs()!.last!
        try check(normalID != failedID, "Failed request reused an active ID")
        let responses = try await collect(failed)
        try check(responses.map(text) == ["invalid request", ""], "Inline error or terminal response lost")
        try check(responses.first?.choices.first?.finish_reason == "error", "Inline error reason lost")
        try check(responses.last?.usage != nil, "Inline error final usage lost")
        try check(await state.pendingRequestCount() == 1, "Inline error failed to clean up or affected other stream")
        try check(await eventually { callbackThread.isFinished }, "Background callback did not return")
        emit(ffi, [usage(normalID)])
        let normalResponses = try await collect(normal)
        try check(normalResponses.map(text) == ["first"], "Inline error affected other stream")
        try check(await state.pendingRequestCount() == 0 && ffi.abortIDs()!.isEmpty, "Inline error or normal completion incorrectly retained/aborted")
        print("PASS: inline FFI error batch and interleaved background stream")
    }

    static func engineDeinit() async throws {
        var engine: MLCEngine? = MLCEngine()
        weak var weakEngine = engine
        weak var weakState = state(engine!)
        weak var weakBridge = JSONFFIEngine.lastCreated()
        var stream: AsyncStream<ChatCompletionStreamResponse>? = await create(engine!)
        try check(stream != nil, "Request stream not created")
        try check(await weakState?.pendingRequestCount() == 1, "Request not registered for teardown test")
        engine = nil
        stream = nil
        try check(await eventually { weakEngine == nil && weakState == nil && weakBridge == nil }, "Callback consumer retained engine, actor or bridge")
        print("PASS: engine, actor and bridge released with unfinished stream")
    }

    static func main() async {
        do {
            try await cancelAndIsolate()
            try await orderedCallbackBatches()
            try await cancelAfterPartial()
            try await concurrentCancellation()
            try await breakAndCompletedCancellation()
            try await cancelledBeforeCreate()
            try await lifecycleAndStaleCallbacks()
            try await inlineErrorAndOtherStream()
            try await engineDeinit()
        } catch {
            print("FAIL: \(error)")
            exit(1)
        }
    }
}
