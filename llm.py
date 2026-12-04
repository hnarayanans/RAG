import os
from dotenv import load_dotenv
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
from groq import Groq

client = Groq(api_key=api_key)
MODEL = "openai/gpt-oss-120b"

question = "Which one is simpler,Cortex M23 or Cortex M33?"


def build_prompt(question, retrieved):
    context = "\n\n".join(
        f"[Source: {r['source']}, page {r['page']}]\n{r['text']}"
        for r, _ in retrieved
    )
    return f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the provided material."
After your answer, list the sources you used as (source, page).

Context:
{context}

Question: {question}
Answer:"""

def generate(prompt):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    print(generate("Say hello in one short sentence."))