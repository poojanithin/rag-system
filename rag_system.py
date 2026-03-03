import chromadb
from docx import Document
from anthropic import Anthropic
import sqlite3
import os
import time
from datetime import datetime 

client = chromadb.PersistentClient(path="./chroma_db")
anthropic_client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))



print("Chromadb client created!")
print(f"client : {client}")
print(f"Data will be stored in : ./chroma_db")

collection = client.get_or_create_collection(name = "my_documents")

print("Collection created!")
print(f"collection name: {collection.name}")

print(f"Number of documents in collection before adding: {collection.count()}")

def generate_answer(query: str, retrieved_docs: list, metadata: list) -> dict:
    """ takes query and retrived documents"""
    """sends them to Claude to generate an Answer"""
    context = "\n\n---\n\n".join(retrieved_docs)
    prompt = f"""Based on the following documents, please answer the question.
    Documents : {context}
    Question : {query} 
    Please provide a clear, accurate answer based only on the information in the documents above. If the documents don't contain enough information to answer fully, say so.
    """
    
    start_time = time.time()
    response = anthropic_client.messages.create(
        model = "claude-sonnet-4-20250514",
        max_tokens = 1024,
        messages = [
            {"role" : "user",
            "content" : prompt}
        ]
    )
    end_time = time.time()
    latency = end_time - start_time
    
    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens
    
    input_cost = input_tokens/1_000_000 * 3.0
    output_cost = output_tokens/1_000_000 * 15.0
    
    total_cost = input_cost + output_cost
    
    answer = response.content[0].text
    sources = []
    for m in metadata:
        sources.append(m["filename"])
        
    return {
        "answer" : answer,
        "sources" : sources,
        "metrics" : {
            "input_tokens" : input_tokens,
            "output_tokens" : output_tokens,
            "total_cost" : round(total_cost, 6),
            "latency_in_seconds": round(latency, 2),
            "model" : "claude-sonnet-4-20250514"
        }
    }
 
def log_to_db(query, sources, model, input_tokens, output_tokens, cost, latency):
    conn = sqlite3.connect('/Users/poojamadhavan/ai_prep/logs.db')
    cursor = conn.cursor()
    sourcesStr = ','.join(sources)
    cursor.execute('''
                   INSERT INTO rag_queries
                   (timestamp, query, sources, model, input_tokens, output_tokens, cost, latency)
                   VALUES (?,?,?,?,?,?,?,?)
                   ''',
                    (datetime.now().isoformat(), query, sourcesStr, model, input_tokens, output_tokens, cost, latency   
    ))
    conn.commit()
    conn.close()
 

def read_docx(filepath: str):
    doc = Document(filepath)
    text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
    return text
    
documents= []
ids= []
metadatas= []

docs_folder = './documents'
for filename in os.listdir(docs_folder):
    if filename.endswith('docx'):
        filepath = os.path.join(docs_folder,filename)
        text = read_docx(filepath)
        documents.append(text)
        ids.append(filename)
        metadatas.append({
            "filename": filename,
            "type": "docx"
        })
        print(f"Read: {filename}, {len(text)} characters")

collection.add(documents=documents,
               ids=ids,
               metadatas=metadatas)


print(f"\nNumber of documents in collection after adding: {collection.count()}")
print(f"Added files: {ids}")


print("\n" + "="*50)
print("searching your documents")
print("\n" + "="*50)

query = "What is the Multi-Model Router?"

print(f"\n Query: {query}") 
print("\n Searching")

results = collection.query(query_texts=[query],
                           n_results=2)

print(f"Found {len(results['documents'][0])}results: )")
print("\n" + "-"*50)

for i, (doc, distance, metadata) in enumerate(zip(
    results['documents'][0],
    results['distances'][0],
    results['metadatas'][0]
)):
    print(f"\nResult {i+1}:")
    print(f"File: {metadata['filename']}")
    print(f"Distance: {distance:.3f}")
    print(f"Preview: {doc[:200]}...")
    print("-"*50)

print("\n" + "=" * 50)
print("GENERATING ANSWER WITH CLAUDE")
print("="*50)

result = generate_answer(
    query = query,
    retrieved_docs = results['documents'][0],
    metadata= results['metadatas'][0]
)
log_to_db(query, result['sources'], result['metrics']['model'], result['metrics']['input_tokens'], result['metrics']['output_tokens'], result['metrics']['total_cost'], result['metrics']['latency_in_seconds'])

print(f"\n Answer: ")
print (result['answer'])
print(f"\n Sources: { ','.join(result['sources']) } ")
print(f"Metrics: ")
print(f"  • Input tokens: {result['metrics']['input_tokens']}")
print(f"  • Output tokens: {result['metrics']['output_tokens']}")
print(f"  • Total cost: ${result['metrics']['total_cost']}")
print(f"  • Latency: {result['metrics']['latency_in_seconds']}s")
print(f"  • Model: {result['metrics']['model']}")

print("=" * 50)

