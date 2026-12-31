#import "LLMEngine.h"
@interface JSONFFIEngine (TestBridge)
+ (JSONFFIEngine *)lastCreatedEngine;
- (NSArray<NSString *> *)requestIDs;
- (NSArray<NSString *> *)abortIDs;
- (void)failNextRequest;
- (void)emit:(NSString *)result;
@end
