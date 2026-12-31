#!/usr/bin/env bash
set -euo pipefail

# Host-side regression for the actual Swift SDK, with only the native inference
# bridge substituted. UIKit is unused by the bridge header and cannot be
# imported on macOS; the temporary header omits that import, not the API.
root="$(cd "$(dirname "$0")/../.." && pwd)"
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT
sdk="$root/ios/MLCSwift/Sources"
tests="$root/tests/ios"
sed '/#import <UIKit\/UIKit.h>/d' "$sdk/ObjC/include/LLMEngine.h" > "$build/LLMEngine.h"
cp "$tests/TestBridge.h" "$build/"
printf 'module MLCEngineObjC { header "TestBridge.h" export * }\n' > "$build/module.modulemap"

clang -fobjc-arc -dynamiclib -framework Foundation -I "$build" \
    "$tests/JSONFFIEngineStub.m" -o "$build/libMLCEngineObjC.dylib"
swiftc -swift-version 5 -module-cache-path "$build/module-cache" \
    -I "$build" -L "$build" -lMLCEngineObjC -Xlinker -rpath -Xlinker "$build" \
    "$sdk"/Swift/*.swift "$tests/RequestLifecycleTests.swift" -o "$build/test"
"$build/test"
