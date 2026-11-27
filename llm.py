import ollama

def ask_llm(prompt: str, system: str = "") -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = ollama.chat(
        model="llama3.2",
        messages=messages,
        options={"temperature": 0},
    )
    return response["message"]["content"]

def ask_llm_structured(prompt: str, system: str, schema_model):
    """Ask the LLM and force the answer to match a Pydantic model."""
    response = ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        format=schema_model.model_json_schema(),
        options={"temperature": 0},
    )
    return schema_model.model_validate_json(response["message"]["content"])