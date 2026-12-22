#include <gtest/gtest.h>

#include "metadata/model.h"
#include "support/json_parser.h"

namespace mlc {
namespace llm {

TEST(ModelMetadata, MaxVerifyTokens) {
  auto metadata = json::ParseToJSONObject(R"({
    "model_type": "llama",
    "quantization": "q0f16",
    "context_window_size": 4096,
    "prefill_chunk_size": 2048,
    "max_batch_size": 8,
    "sliding_window_size": -1,
    "attention_sink_size": 0,
    "tensor_parallel_shards": 1,
    "kv_cache": {
      "num_hidden_layers": 1, "head_dim": 64, "num_attention_heads": 2, "num_key_value_heads": 2
    },
    "params": [],
    "memory_usage": {}
  })");
  json::Object config;
  EXPECT_TRUE(ModelMetadata::FromJSON(metadata, config).CanVerify(2048));
  for (int64_t limit : {1, 8, 2048}) {
    metadata.Set("max_verify_tokens", limit);
    auto model = ModelMetadata::FromJSON(metadata, config);
    EXPECT_TRUE(model.CanVerify(limit));
    EXPECT_FALSE(model.CanVerify(limit + 1));
  }
  for (int64_t limit : {-1, 0, 2049}) {
    metadata.Set("max_verify_tokens", limit);
    EXPECT_THROW(ModelMetadata::FromJSON(metadata, config), tvm::ffi::Error);
  }
}

}  // namespace llm
}  // namespace mlc
