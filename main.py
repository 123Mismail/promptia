from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Optional
import uuid
from agents import Runner
from prompt_generate import prompt_generator_agent
from sentence_transformers import SentenceTransformer
from supabase import create_client, Client
import os

# --------------------------
# Setup
# --------------------------
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# FastAPI app
app = FastAPI(title="Prompt Management API", version="1.0.0")

# --------------------------
# Data Models
# --------------------------
class Prompt(BaseModel):
    id: Optional[str] = None
    title: str
    content: str

class GenerateRequest(BaseModel):
    query: str   # 👈 will come from UI

class SavePromptRequest(BaseModel):
    title: str
    content: str

# --------------------------
# Embedding Function
# --------------------------
def embed_text(prompt_text: str):
    """Return a dense vector embedding for given text"""
    return embedding_model.encode(prompt_text).tolist()

# --------------------------
# In-Memory DB (for demo)
# --------------------------
db: Dict[str, Prompt] = {}

# --------------------------
# Endpoints
# --------------------------



# 2. Save prompt to Supabase Vector DB
@app.post("/prompts")
def save_prompt(request: SavePromptRequest):
    try:
        prompt_id = str(uuid.uuid4())

        # Get embeddings
        embedding = embed_text(request.content)

        # Save to Supabase (put title inside metadata)
        data = {
             
            "content": request.content,
            "metadata": {"title": request.title},  # 👈 title goes here
            "embedding": embedding
        }

        supabase.table("documents").insert(data).execute()

        return {
            "message": "Prompt saved to Supabase",
            "title": request.title,
            "content": request.content
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

 
# 3. Update prompt in Supabase
@app.put("/prompts/{prompt_id}")
def update_prompt(prompt_id: str, updated_prompt: SavePromptRequest):
    try:
        # Recompute embedding (optional: only if content changed)
        embedding = embed_text(updated_prompt.content)

        data = {
            "content": updated_prompt.content,
            "metadata": {"title": updated_prompt.title},
            "embedding": embedding
        }

        result = supabase.table("documents") \
                         .update(data) \
                         .eq("id", prompt_id) \
                         .execute()

        if not result.data:
            raise HTTPException(status_code=404, detail="Prompt not found")

        return {"message": "Prompt updated successfully", "data": result.data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 4. Delete prompt in Supabase
@app.delete("/prompts/{prompt_id}")
def delete_prompt(prompt_id: str):
    try:
        result = supabase.table("documents") \
                         .delete() \
                         .eq("id", prompt_id) \
                         .execute()

        if not result.data:
            raise HTTPException(status_code=404, detail="Prompt not found")

        return {"message": "Prompt deleted successfully", "data": result.data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 5. Generate prompt with Agent
@app.post("/prompts/generate", response_model=Prompt)
async def generate_prompt(request: GenerateRequest):
    try:
        response = await Runner.run(
            prompt_generator_agent,
            request.query
        )
        generated_text = response.final_output

        prompt_id = str(uuid.uuid4())
        prompt = Prompt(id=prompt_id, title="AI Generated Prompt", content=generated_text)
        db[prompt_id] = prompt
        return prompt
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/prompts/vector-search")
def vector_search(query: str):
    try:
        query_embedding = embed_text(query)

        result = supabase.rpc(
            "match_documents",
            {"query_embedding": query_embedding, "match_count": 3}
        ).execute()

        return result.data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

