

def run_hf():
    from llm_engine import LLMEngineHF
    from llm_engine.utils.session import SamplingParams

    engine = LLMEngineHF(
        model_name="Qwen/Qwen3-0.6B",
        config={
            "device": "cpu",      
            "max_batch_size": 8,
            "use_kv_cache": True,
        },
    )

    sampling = SamplingParams(
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        max_new_tokens=20,
        stop_token_id=engine.tokenizer.eos_token_id,
    )

    text = "The meaning of life is"
    # text = "Give me a short introduction to large language model."
    out = engine.generate(text, sampling)
    print(">>>", out)

    print("\n=== Stream generation ===")
    prompt = "The meaning of life is"
    print(f"{prompt}", end="", flush=True)
    for chunk in engine.stream_generate(prompt, sampling):
        print(chunk, end="", flush=True)