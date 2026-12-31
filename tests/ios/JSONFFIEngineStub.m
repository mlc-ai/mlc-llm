#import "TestBridge.h"
static __weak JSONFFIEngine *lastCreated;
@implementation JSONFFIEngine {
    void (^_streamCallback)(NSString *);
    NSMutableArray<NSString *> *_requestIDs, *_abortIDs;
    BOOL _failNextRequest;
}
- (instancetype)init {
    if ((self = [super init])) {
        _requestIDs = [NSMutableArray new];
        _abortIDs = [NSMutableArray new];
        lastCreated = self;
    }
    return self;
}
- (void)initBackgroundEngine:(void (^)(NSString *))streamCallback {
    _streamCallback = [streamCallback copy];
}
- (void)reload:(NSString *)engineConfig {}
- (void)unload {}
- (void)reset {}
- (void)chatCompletion:(NSString *)requestJSON requestID:(NSString *)requestID {
    BOOL shouldFail;
    @synchronized(self) {
        [_requestIDs addObject:requestID];
        shouldFail = _failNextRequest;
        _failNextRequest = NO;
    }
    if (shouldFail) {
        // JSONFFIEngine::StreamBackError invokes the callback inline with
        // both the error and final usage in a single batch.
        NSArray *batch = @[
            @{@"id": requestID, @"system_fingerprint": @"", @"choices": @[
                @{@"index": @0, @"finish_reason": @"error",
                  @"delta": @{@"role": @"assistant", @"content": @"invalid request"}}]},
            @{@"id": requestID, @"system_fingerprint": @"", @"choices": @[],
              @"usage": @{@"prompt_tokens": @0, @"completion_tokens": @0, @"total_tokens": @0}}
        ];
        NSData *data = [NSJSONSerialization dataWithJSONObject:batch options:0 error:NULL];
        _streamCallback([[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding]);
    }
}
- (void)abort:(NSString *)requestID {
    @synchronized(self) { [_abortIDs addObject:requestID]; }
    // Real JSONFFIEngine::Abort erases its request_map_; no terminal
    // response is guaranteed after abort. Simulate that contract.
}
- (void)runBackgroundLoop {}
- (void)runBackgroundStreamBackLoop {}
- (void)exitBackgroundLoop {}
- (NSArray<NSString *> *)requestIDs {
    @synchronized(self) { return [_requestIDs copy]; }
}
- (NSArray<NSString *> *)abortIDs {
    @synchronized(self) { return [_abortIDs copy]; }
}
- (void)failNextRequest {
    @synchronized(self) { _failNextRequest = YES; }
}
- (void)emit:(NSString *)result {
    _streamCallback(result);
}
+ (JSONFFIEngine *)lastCreatedEngine { return lastCreated; }
@end
