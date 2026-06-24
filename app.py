from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from main import process_user_query

app = FastAPI()

class QueryRequest(BaseModel):
    user_query: str

@app.post("/process_query/")
def process_query(request: QueryRequest):
    try:
        results = process_user_query(request.user_query)

        # Ensure results are JSON-serializable
        if isinstance(results, list):
            return {"results": [dict(row) if isinstance(row, dict) else row for row in results]}

        return {"results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

