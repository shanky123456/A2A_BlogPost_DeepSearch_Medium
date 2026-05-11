#!/usr/bin/env python3
"""
DeepSearch Agent Server - A2A Protocol Implementation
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
from crewai import Agent, LLM, Task, Crew
from crewai_tools import LinkupSearchTool
import requests
from dotenv import load_dotenv
import uvicorn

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
    "name": "DeepSearch Research Agent",
    "description": "Advanced research agent specializing in web scraping and comprehensive analysis using AI",
    "version": "2.0.0",
    "provider": {
        "name": "ACP Research Labs",
        "organization": "Advanced AI Systems",
        "url": "https://acp-research.example.com"
    },
    "url": "http://localhost:8003",
    "documentationUrl": "https://docs.acp-research.example.com/deepsearch",
    "capabilities": {
        "streaming": True,
        "pushNotifications": True,
        "stateTransitionHistory": True
    },
    "authentication": {
        "schemes": ["none"]  # For demo purposes
    },
    "defaultInputModes": ["text", "data"],
    "defaultOutputModes": ["text", "data"],
    "skills": [
        {
            "id": "web-research",
            "name": "Web Research & Analysis",
            "description": "Comprehensive web research using LINKUP and AI analysis",
            "tags": ["research", "web-scraping", "analysis"],
            "inputModes": ["text", "data"],
            "outputModes": ["text", "data"],
            "examples": [
                {
                    "input": "Research latest developments in quantum computing",
                    "output": "Comprehensive research report with sources and analysis"
                }
            ]
        },
        {
            "id": "data-synthesis",
            "name": "Data Synthesis",
            "description": "Synthesize and analyze information from multiple sources",
            "tags": ["analysis", "synthesis", "insights"],
            "inputModes": ["text", "data"],
            "outputModes": ["text", "data"]
        }
    ]
}

# Global task storage (in production, use a proper database)
tasks_storage: Dict[str, A2ATask] = {}

# Initialize FastAPI app
app = FastAPI(
    title="DeepSearch Agent - A2A Protocol",
    description="Advanced research agent implementing Google's A2A protocol",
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

# Initialize Groq LLM and LINKUP tool
groq_llm = LLM(
    model="groq/llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
)

# Initialize LINKUP tool using the proper CrewAI tool
linkup_tool = LinkupSearchTool(api_key=os.getenv("LINKUP_API_KEY"))

# Create DeepSearch agent
deepsearch_agent = Agent(
    role='Deep Research Specialist',
    goal='Conduct comprehensive research on given topics using web scraping and AI analysis',
    backstory="""You are an expert researcher with advanced capabilities in web scraping, 
    data analysis, and information synthesis. You use cutting-edge tools to gather 
    information from multiple sources and provide comprehensive, well-structured research reports.""",
    llm=groq_llm,
    tools=[linkup_tool],
    verbose=True,
    allow_delegation=False
)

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
        
        # Extract JSON-RPC parameters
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
        
        # Process the research task
        result = await process_research_task(task, message)
        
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
                async for update in process_research_task_streaming(task, message):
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

# Research Processing Functions

async def process_research_task(task: A2ATask, message: Dict[str, Any]) -> A2ATask:
    """Process research task synchronously"""
    try:
        task.status = TaskStatus.WORKING
        task.updated_at = datetime.now(timezone.utc).isoformat()
        
        # Extract research topic from message
        topic = extract_topic_from_message(message)
        
        # Create research task for CrewAI
        research_task = Task(
            description=f"""
            Research the topic: "{topic}"
            
            Your task is to:
            1. Identify relevant websites and sources for this topic
            2. Use the LINKUP tool to search and scrape content from relevant sources
            3. Analyze and synthesize the information
            4. Provide a comprehensive research summary with key insights
            5. Include relevant facts, statistics, and recent developments
            6. Cite your sources
            
            Focus on providing accurate, up-to-date, and comprehensive information.
            """,
            expected_output="""A detailed research report containing:
            - Executive summary of findings
            - Key insights and important facts
            - Recent developments and trends
            - Relevant statistics and data points
            - Source citations
            - Recommendations for further reading""",
            agent=deepsearch_agent
        )
        
        # Create and execute crew
        research_crew = Crew(
            agents=[deepsearch_agent],
            tasks=[research_task],
            verbose=True
        )
        
        result = research_crew.kickoff()
        research_content = result.raw if hasattr(result, 'raw') else str(result)
        
        # Create artifact with research results
        artifact = Artifact(
            name="research_report",
            description=f"Comprehensive research report on: {topic}",
            parts=[
                asdict(TextPart(text=research_content)),
                asdict(DataPart(data={
                    "topic": topic,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "agent": "DeepSearch Research Agent",
                    "sources_scraped": True,
                    "analysis_completed": True
                }))
            ]
        )
        
        task.artifacts = [artifact]
        task.status = TaskStatus.COMPLETED
        task.updated_at = datetime.now(timezone.utc).isoformat()
        
        return task
        
    except Exception as e:
        task.status = TaskStatus.FAILED
        task.updated_at = datetime.now(timezone.utc).isoformat()
        
        # Create error artifact
        error_artifact = Artifact(
            name="error_report",
            description="Research task failed",
            parts=[
                asdict(TextPart(text=f"Research failed: {str(e)}. Please check your API keys and try again.")),
                asdict(DataPart(data={
                    "error": str(e),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "status": "failed"
                }))
            ]
        )
        
        task.artifacts = [error_artifact]
        return task

async def process_research_task_streaming(task: A2ATask, message: Dict[str, Any]):
    """Process research task with streaming updates"""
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
        
        topic = extract_topic_from_message(message)
        
        # Simulate streaming updates
        yield {
            "jsonrpc": "2.0",
            "method": "taskArtifactUpdate",
            "params": {
                "taskId": task.id,
                "artifact": asdict(Artifact(
                    name="progress_update",
                    description="Research progress",
                    parts=[asdict(TextPart(text=f"🔍 Starting research on: {topic}"))]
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
                    description="Research progress",
                    parts=[asdict(TextPart(text="🌐 Scraping web sources..."))]
                ))
            }
        }
        
        # Process the actual research
        processed_task = await process_research_task(task, message)
        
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
            yield {
                "jsonrpc": "2.0",
                "method": "taskArtifactUpdate",
                "params": {
                    "taskId": task.id,
                    "artifact": asdict(processed_task.artifacts[0])
                }
            }
            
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
                    "message": f"Research failed: {str(e)}"
                }
            }
        }

def extract_topic_from_message(message: Dict[str, Any]) -> str:
    """Extract research topic from A2A message"""
    parts = message.get("parts", [])
    
    for part in parts:
        if part.get("type") == "text":
            return part.get("text", "Unknown topic")
        elif part.get("type") == "data":
            data = part.get("data", {})
            if "topic" in data:
                return data["topic"]
            elif "query" in data:
                return data["query"]
    
    return "Unknown research topic"

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "protocol": "A2A", "version": "2.0.0"}

if __name__ == "__main__":
    print("🚀 Starting DeepSearch Agent - A2A Protocol Server")
    print("📋 Agent Card available at: http://localhost:8003/.well-known/agent.json")
    print("🔍 Research capabilities: Web scraping, AI analysis, data synthesis")
    
    uvicorn.run(
        "deepsearch_server_a2a:app",
        host="0.0.0.0",
        port=8003,
        reload=True,
        log_level="info"
    ) 