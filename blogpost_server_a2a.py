#!/usr/bin/env python3
"""
BlogPost Generator Agent Server - A2A Protocol Implementation
Based on Google's Agent-to-Agent (A2A) Protocol specification
"""

import os
import json
import uuid
import asyncio
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional
from enum import Enum
from dataclasses import dataclass, asdict
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from typing_extensions import TypedDict
from dotenv import load_dotenv
import uvicorn
import httpx
from langchain_mistralai import ChatMistralAI

# Load environment variables
load_dotenv()

# A2A Protocol Data Models
class TaskStatus(str, Enum):
    SUBMITTED = "submitted"
    WORKING = "working"
    INPUT_REQUIRED = "input-required"
    COMPLETED = "completed"
    CANCELED = "canceled"
    FAILED = "failed"
    UNKNOWN = "unknown"

class MessageRole(str, Enum):
    USER = "user"
    AGENT = "agent"

@dataclass
class TextPart:
    type: str = "text"
    text: str = ""
    metadata: Optional[Dict[str, Any]] = None

@dataclass
class DataPart:
    type: str = "data"
    data: Dict[str, Any] = None
    metadata: Optional[Dict[str, Any]] = None

@dataclass
class FilePart:
    type: str = "file"
    file: Dict[str, Any] = None
    metadata: Optional[Dict[str, Any]] = None

@dataclass
class Message:
    role: MessageRole
    parts: List[Dict[str, Any]]
    metadata: Optional[Dict[str, Any]] = None

@dataclass
class Artifact:
    name: Optional[str] = None
    description: Optional[str] = None
    parts: List[Dict[str, Any]] = None
    index: Optional[int] = None
    append: bool = False
    lastChunk: bool = True
    metadata: Optional[Dict[str, Any]] = None

@dataclass
class A2ATask:
    id: str
    status: TaskStatus
    sessionId: Optional[str] = None
    artifacts: List[Artifact] = None
    metadata: Optional[Dict[str, Any]] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    
    def __post_init__(self):
        if self.artifacts is None:
            self.artifacts = []
        if self.created_at is None:
            self.created_at = datetime.now(timezone.utc).isoformat()
        if self.updated_at is None:
            self.updated_at = self.created_at

# A2A Agent Card
AGENT_CARD = {
    "name": "BlogPost Generator Agent",
    "description": "Advanced content creation agent specializing in generating high-quality blog posts from research data",
    "version": "2.0.0",
    "provider": {
        "name": "ACP Content Labs",
        "organization": "Advanced AI Systems", 
        "url": "https://acp-content.example.com"
    },
    "url": "http://localhost:8004",
    "documentationUrl": "https://docs.acp-content.example.com/blogpost",
    "capabilities": {
        "streaming": True,
        "pushNotifications": True,
        "stateTransitionHistory": True
    },
    "authentication": {
        "schemes": ["none"]  # For demo purposes
    },
    "defaultInputModes": ["text", "data"],
    "defaultOutputModes": ["text", "data", "file"],
    "skills": [
        {
            "id": "blog-generation",
            "name": "Blog Post Generation",
            "description": "Generate SEO-optimized blog posts from research content using LangGraph workflow",
            "tags": ["content-creation", "blog", "seo", "writing"],
            "inputModes": ["text", "data"],
            "outputModes": ["text", "data", "file"],
            "examples": [
                {
                    "input": "Research data about AI trends",
                    "output": "Complete blog post with title, content, and markdown file"
                }
            ]
        },
        {
            "id": "content-optimization",
            "name": "Content Optimization",
            "description": "Optimize content for SEO and readability",
            "tags": ["seo", "optimization", "readability"],
            "inputModes": ["text", "data"],
            "outputModes": ["text", "data"]
        },
        {
            "id": "markdown-generation",
            "name": "Markdown File Generation", 
            "description": "Generate and save blog posts as markdown files",
            "tags": ["markdown", "file-generation", "export"],
            "inputModes": ["text", "data"],
            "outputModes": ["file", "data"]
        }
    ]
}

# Global task storage
tasks_storage: Dict[str, A2ATask] = {}

# Initialize FastAPI app
app = FastAPI(
    title="BlogPost Generator Agent - A2A Protocol",
    description="Advanced content creation agent implementing Google's A2A protocol",
    version="2.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Groq LLM
blog_llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.7
)

# blog_llm = ChatMistralAI(
#     model="mistral-large-latest",
#     api_key=os.getenv("MISTRAL_API_KEY"),
#     temperature=0.7
# )
# LangGraph State Definition
class BlogState(TypedDict):
    topic: str
    research_content: str
    blog_title: str
    blog_content: str
    filename: str
    task_id: str

# LangGraph Workflow Nodes
def generate_title_node(state: BlogState) -> BlogState:
    """Generate an engaging blog title"""
    prompt = f"""
    Based on the following research content about "{state['topic']}", 
    create an engaging, SEO-friendly blog post title.
    
    Research content: {state['research_content'][:500]}...
    
    Requirements:
    - Make it catchy and engaging
    - Keep it under 60 characters for SEO
    - Make it informative and clear
    
    Return only the title, nothing else.
    """
    
    response = blog_llm.invoke([{"role": "user", "content": prompt}])
    state["blog_title"] = response.content.strip()
    return state

def generate_blog_content_node(state: BlogState) -> BlogState:
    """Generate the full blog post content"""
    prompt = f"""
    Create a comprehensive, well-structured blog post based on the following research:
    
    Topic: {state['topic']}
    Title: {state['blog_title']}
    Research Content: {state['research_content']}
    
    Requirements:
    - Write in an engaging, professional tone
    - Use markdown formatting
    - Include proper headings (##, ###)
    - Add bullet points and numbered lists where appropriate
    - Include a compelling introduction and conclusion
    - Make it SEO-friendly with natural keyword usage
    - Aim for 800-1500 words
    - Include relevant insights from the research
    - Add a "Key Takeaways" section at the end
    
    Structure:
    1. Introduction
    2. Main content sections with subheadings
    3. Key insights and findings
    4. Key Takeaways
    5. Conclusion
    
    Return the complete blog post in markdown format.
    """
    
    response = blog_llm.invoke([{"role": "user", "content": prompt}])
    state["blog_content"] = response.content.strip()
    return state

def save_blog_node(state: BlogState) -> BlogState:
    """Save the blog post to a markdown file"""
    try:
        # Create filename from title
        safe_title = "".join(c for c in state["blog_title"] if c.isalnum() or c in (' ', '-', '_')).rstrip()
        safe_title = safe_title.replace(' ', '_').lower()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"blog_{timestamp}_{safe_title[:50]}.md"
        
        # Create the complete blog post with metadata
        blog_post = f"""---
title: "{state['blog_title']}"
date: {datetime.now().strftime("%Y-%m-%d")}
topic: "{state['topic']}"
generated_by: BlogPost Generator Agent A2A
task_id: "{state['task_id']}"
protocol: A2A
---

# {state['blog_title']}

{state['blog_content']}

---
*This blog post was automatically generated using the A2A protocol by the BlogPost Generator Agent based on research data.*
"""
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(blog_post)
        state["filename"] = filename
        
    except Exception as e:
        state["filename"] = f"Error saving file: {str(e)}"
    
    return state

# Create the blog generation workflow
def create_blog_workflow():
    workflow = StateGraph(BlogState)
    
    # Add nodes
    workflow.add_node("generate_title", generate_title_node)
    workflow.add_node("generate_content", generate_blog_content_node)
    workflow.add_node("save_blog", save_blog_node)
    
    # Add edges
    workflow.set_entry_point("generate_title")
    workflow.add_edge("generate_title", "generate_content")
    workflow.add_edge("generate_content", "save_blog")
    workflow.add_edge("save_blog", END)
    
    return workflow.compile()

blog_workflow = create_blog_workflow()

# A2A Protocol Routes

@app.get("/.well-known/agent.json")
async def get_agent_card():
    """A2A Protocol: Agent Card Discovery Endpoint"""
    return JSONResponse(content=AGENT_CARD)

@app.post("/a2a/tasks/send")
async def tasks_send(request: Request):
    """A2A Protocol: Send task (synchronous)"""
    try:
        body = await request.json()
        
        task_id = body.get("params", {}).get("id")
        message = body.get("params", {}).get("message", {})
        session_id = body.get("params", {}).get("sessionId")
        metadata = body.get("params", {}).get("metadata", {})
        
        if not task_id:
            return JSONResponse(
                status_code=400,
                content={
                    "jsonrpc": "2.0",
                    "id": body.get("id"),
                    "error": {
                        "code": -32602,
                        "message": "Invalid params: 'id' is required"
                    }
                }
            )
        
        # Create or update task
        if task_id in tasks_storage:
            task = tasks_storage[task_id]
            task.status = TaskStatus.WORKING
            task.updated_at = datetime.now(timezone.utc).isoformat()
        else:
            task = A2ATask(
                id=task_id,
                status=TaskStatus.SUBMITTED,
                sessionId=session_id,
                metadata=metadata
            )
            tasks_storage[task_id] = task
        
        # Process the blog generation task
        result = await process_blog_task(task, message)
        
        return JSONResponse(content={
            "jsonrpc": "2.0",
            "id": body.get("id"),
            "result": asdict(result)
        })
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "jsonrpc": "2.0",
                "id": body.get("id", None),
                "error": {
                    "code": -32603,
                    "message": f"Internal error: {str(e)}"
                }
            }
        )

@app.post("/a2a/tasks/sendSubscribe")
async def tasks_send_subscribe(request: Request):
    """A2A Protocol: Send task with streaming updates (SSE)"""
    try:
        body = await request.json()
        
        task_id = body.get("params", {}).get("id")
        message = body.get("params", {}).get("message", {})
        session_id = body.get("params", {}).get("sessionId")
        metadata = body.get("params", {}).get("metadata", {})
        
        if not task_id:
            return JSONResponse(
                status_code=400,
                content={
                    "jsonrpc": "2.0",
                    "id": body.get("id"),
                    "error": {
                        "code": -32602,
                        "message": "Invalid params: 'id' is required"
                    }
                }
            )
        
        # Create task
        task = A2ATask(
            id=task_id,
            status=TaskStatus.SUBMITTED,
            sessionId=session_id,
            metadata=metadata
        )
        tasks_storage[task_id] = task
        
        async def event_generator():
            try:
                # Send initial status
                yield f"data: {json.dumps({'jsonrpc': '2.0', 'method': 'taskStatusUpdate', 'params': {'taskId': task_id, 'status': 'submitted'}})}\n\n"
                
                # Process task with streaming updates
                async for update in process_blog_task_streaming(task, message):
                    yield f"data: {json.dumps(update)}\n\n"
                    
            except Exception as e:
                error_event = {
                    "jsonrpc": "2.0",
                    "method": "error",
                    "params": {
                        "taskId": task_id,
                        "error": {
                            "code": -32603,
                            "message": f"Processing error: {str(e)}"
                        }
                    }
                }
                yield f"data: {json.dumps(error_event)}\n\n"
        
        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "Access-Control-Allow-Origin": "*",
            }
        )
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "jsonrpc": "2.0",
                "id": body.get("id", None),
                "error": {
                    "code": -32603,
                    "message": f"Internal error: {str(e)}"
                }
            }
        )

@app.post("/a2a/tasks/get")
async def tasks_get(request: Request):
    """A2A Protocol: Get task status"""
    try:
        body = await request.json()
        task_id = body.get("params", {}).get("id")
        
        if not task_id:
            return JSONResponse(
                status_code=400,
                content={
                    "jsonrpc": "2.0",
                    "id": body.get("id"),
                    "error": {
                        "code": -32602,
                        "message": "Invalid params: 'id' is required"
                    }
                }
            )
        
        if task_id not in tasks_storage:
            return JSONResponse(
                status_code=404,
                content={
                    "jsonrpc": "2.0",
                    "id": body.get("id"),
                    "error": {
                        "code": -32001,
                        "message": "Task not found"
                    }
                }
            )
        
        task = tasks_storage[task_id]
        return JSONResponse(content={
            "jsonrpc": "2.0",
            "id": body.get("id"),
            "result": asdict(task)
        })
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "jsonrpc": "2.0",
                "id": body.get("id", None),
                "error": {
                    "code": -32603,
                    "message": f"Internal error: {str(e)}"
                }
            }
        )

@app.post("/a2a/tasks/cancel")
async def tasks_cancel(request: Request):
    """A2A Protocol: Cancel task"""
    try:
        body = await request.json()
        task_id = body.get("params", {}).get("id")
        
        if not task_id:
            return JSONResponse(
                status_code=400,
                content={
                    "jsonrpc": "2.0",
                    "id": body.get("id"),
                    "error": {
                        "code": -32602,
                        "message": "Invalid params: 'id' is required"
                    }
                }
            )
        
        if task_id not in tasks_storage:
            return JSONResponse(
                status_code=404,
                content={
                    "jsonrpc": "2.0",
                    "id": body.get("id"),
                    "error": {
                        "code": -32001,
                        "message": "Task not found"
                    }
                }
            )
        
        task = tasks_storage[task_id]
        task.status = TaskStatus.CANCELED
        task.updated_at = datetime.now(timezone.utc).isoformat()
        
        return JSONResponse(content={
            "jsonrpc": "2.0",
            "id": body.get("id"),
            "result": asdict(task)
        })
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "jsonrpc": "2.0",
                "id": body.get("id", None),
                "error": {
                    "code": -32603,
                    "message": f"Internal error: {str(e)}"
                }
            }
        )

# Blog Processing Functions

async def process_blog_task(task: A2ATask, message: Dict[str, Any]) -> A2ATask:
    """Process blog generation task synchronously"""
    try:
        task.status = TaskStatus.WORKING
        task.updated_at = datetime.now(timezone.utc).isoformat()
        
        # Extract research content and topic from message
        research_content, topic = extract_content_from_message(message)
        
        # Generate blog post using LangGraph workflow
        initial_state = BlogState(
            topic=topic,
            research_content=research_content,
            blog_title="",
            blog_content="",
            filename="",
            task_id=task.id
        )
        
        final_state = blog_workflow.invoke(initial_state)
        
        # Create artifacts
        artifacts = []
        
        # Text content artifact
        text_artifact = Artifact(
            name="blog_post_content",
            description=f"Generated blog post: {final_state['blog_title']}",
            parts=[
                asdict(TextPart(text=final_state['blog_content'])),
                asdict(DataPart(data={
                    "title": final_state['blog_title'],
                    "topic": final_state['topic'],
                    "word_count": len(final_state['blog_content'].split()),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "agent": "BlogPost Generator Agent A2A"
                }))
            ]
        )
        artifacts.append(text_artifact)
        
        # File artifact (if saved successfully)
        if not final_state['filename'].startswith("Error"):
            try:
                with open(final_state['filename'], 'r', encoding='utf-8') as f:
                    file_content = f.read()
                
                file_artifact = Artifact(
                    name="markdown_file",
                    description=f"Blog post markdown file: {final_state['filename']}",
                    parts=[
                        asdict(FilePart(file={
                            "name": final_state['filename'],
                            "mimeType": "text/markdown",
                            "bytes": file_content  # In production, use base64 encoding
                        })),
                        asdict(DataPart(data={
                            "filename": final_state['filename'],
                            "file_size": len(file_content),
                            "saved_at": datetime.now(timezone.utc).isoformat()
                        }))
                    ]
                )
                artifacts.append(file_artifact)
            except Exception as file_error:
                print(f"Warning: Could not read saved file: {file_error}")
        
        task.artifacts = artifacts
        task.status = TaskStatus.COMPLETED
        task.updated_at = datetime.now(timezone.utc).isoformat()
        
        return task
        
    except Exception as e:
        task.status = TaskStatus.FAILED
        task.updated_at = datetime.now(timezone.utc).isoformat()
        
        # Create error artifact
        error_artifact = Artifact(
            name="error_report",
            description="Blog generation task failed",
            parts=[
                asdict(TextPart(text=f"Blog generation failed: {str(e)}. Please check your API keys and input data.")),
                asdict(DataPart(data={
                    "error": str(e),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "status": "failed"
                }))
            ]
        )
        
        task.artifacts = [error_artifact]
        return task

async def process_blog_task_streaming(task: A2ATask, message: Dict[str, Any]):
    """Process blog generation task with streaming updates"""
    try:
        # Update to working status
        task.status = TaskStatus.WORKING
        task.updated_at = datetime.now(timezone.utc).isoformat()
        
        yield {
            "jsonrpc": "2.0",
            "method": "taskStatusUpdate",
            "params": {
                "taskId": task.id,
                "status": "working"
            }
        }
        
        research_content, topic = extract_content_from_message(message)
        
        # Stream progress updates
        yield {
            "jsonrpc": "2.0",
            "method": "taskArtifactUpdate",
            "params": {
                "taskId": task.id,
                "artifact": asdict(Artifact(
                    name="progress_update",
                    description="Blog generation progress",
                    parts=[asdict(TextPart(text=f"📝 Starting blog generation for: {topic}"))]
                ))
            }
        }
        
        await asyncio.sleep(1)
        
        yield {
            "jsonrpc": "2.0",
            "method": "taskArtifactUpdate", 
            "params": {
                "taskId": task.id,
                "artifact": asdict(Artifact(
                    name="progress_update",
                    description="Blog generation progress",
                    parts=[asdict(TextPart(text="🎯 Generating SEO-optimized title..."))]
                ))
            }
        }
        
        await asyncio.sleep(1)
        
        yield {
            "jsonrpc": "2.0",
            "method": "taskArtifactUpdate",
            "params": {
                "taskId": task.id,
                "artifact": asdict(Artifact(
                    name="progress_update",
                    description="Blog generation progress",
                    parts=[asdict(TextPart(text="✍️ Creating comprehensive blog content..."))]
                ))
            }
        }
        
        await asyncio.sleep(1)
        
        yield {
            "jsonrpc": "2.0",
            "method": "taskArtifactUpdate",
            "params": {
                "taskId": task.id,
                "artifact": asdict(Artifact(
                    name="progress_update",
                    description="Blog generation progress",
                    parts=[asdict(TextPart(text="💾 Saving markdown file..."))]
                ))
            }
        }
        
        # Process the actual blog generation
        processed_task = await process_blog_task(task, message)
        
        # Send final result
        yield {
            "jsonrpc": "2.0",
            "method": "taskStatusUpdate",
            "params": {
                "taskId": task.id,
                "status": processed_task.status.value
            }
        }
        
        if processed_task.artifacts:
            for artifact in processed_task.artifacts:
                yield {
                    "jsonrpc": "2.0",
                    "method": "taskArtifactUpdate",
                    "params": {
                        "taskId": task.id,
                        "artifact": asdict(artifact)
                    }
                }
                await asyncio.sleep(0.5)
            
    except Exception as e:
        task.status = TaskStatus.FAILED
        yield {
            "jsonrpc": "2.0",
            "method": "taskStatusUpdate",
            "params": {
                "taskId": task.id,
                "status": "failed"
            }
        }
        
        yield {
            "jsonrpc": "2.0",
            "method": "error",
            "params": {
                "taskId": task.id,
                "error": {
                    "code": -32603,
                    "message": f"Blog generation failed: {str(e)}"
                }
            }
        }

def extract_content_from_message(message: Dict[str, Any]) -> tuple[str, str]:
    """Extract research content and topic from A2A message"""
    parts = message.get("parts", [])
    research_content = ""
    topic = "Unknown Topic"
    
    for part in parts:
        if part.get("type") == "text":
            content = part.get("text", "")
            if not research_content:  # First text part is main content
                research_content = content
            # Try to extract topic from content
            if "topic:" in content.lower():
                lines = content.split('\n')
                for line in lines:
                    if "topic:" in line.lower():
                        topic = line.split(':', 1)[-1].strip()
                        break
            elif len(content.strip()) > 10 and len(content.strip()) < 200:
                # If short content, might be the topic itself
                if not research_content or len(research_content) < 100:
                    topic = content.strip()[:100]
                    
        elif part.get("type") == "data":
            data = part.get("data", {})
            if "research_content" in data:
                research_content = data["research_content"]
            if "topic" in data:
                topic = data["topic"]
            elif "query" in data:
                topic = data["query"]
    
    # If we still don't have research content, use the first text part
    if not research_content:
        for part in parts:
            if part.get("type") == "text":
                research_content = part.get("text", "No research content provided")
                break
    
    # Extract topic from research content if not found
    if topic == "Unknown Topic" and research_content:
        lines = research_content.split('\n')
        for line in lines[:5]:  # Check first 5 lines
            line = line.strip()
            if line and len(line) > 10 and len(line) < 150:
                topic = line
                break
    
    return research_content, topic

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "protocol": "A2A", "version": "2.0.0"}

if __name__ == "__main__":
    print("🚀 Starting BlogPost Generator Agent - A2A Protocol Server")
    print("📋 Agent Card available at: http://localhost:8004/.well-known/agent.json")
    print("✍️ Content capabilities: Blog generation, SEO optimization, markdown files")
    
    uvicorn.run(
        "blogpost_server_a2a:app",
        host="0.0.0.0",
        port=8004,
        reload=True,
        log_level="info"
    ) 