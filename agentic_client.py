#!/usr/bin/env python3
"""
Agentic Client - A2A Protocol Implementation
Based on Google's Agent-to-Agent (A2A) Protocol specification
"""

import asyncio
import json
import uuid
import httpx
import sys
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict

# A2A Protocol Data Models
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
    role: str  # "user" or "agent"
    parts: List[Dict[str, Any]]
    metadata: Optional[Dict[str, Any]] = None

class A2AClient:
    """A2A Protocol Client for communicating with agents"""
    
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip('/')
        self.client = httpx.AsyncClient(timeout=300.0)  # 5 minute timeout
        
    async def __aenter__(self):
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.client.aclose()
    
    async def discover_agent(self) -> Dict[str, Any]:
        """Discover agent capabilities via Agent Card"""
        try:
            response = await self.client.get(f"{self.base_url}/.well-known/agent.json")
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"❌ Failed to discover agent at {self.base_url}: {e}")
            return {}
    
    async def send_task(self, task_id: str, message: Message, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Send task using A2A protocol (synchronous)"""
        payload = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tasks/send",
            "params": {
                "id": task_id,
                "message": asdict(message),
                "sessionId": session_id,
                "metadata": {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "client": "A2A Agentic Client"
                }
            }
        }
        
        try:
            response = await self.client.post(f"{self.base_url}/a2a/tasks/send", json=payload)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "error": {
                    "code": -32603,
                    "message": f"Request failed: {str(e)}"
                }
            }
    
    async def send_task_subscribe(self, task_id: str, message: Message, session_id: Optional[str] = None):
        """Send task with streaming updates using A2A protocol (SSE)"""
        payload = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tasks/sendSubscribe",
            "params": {
                "id": task_id,
                "message": asdict(message),
                "sessionId": session_id,
                "metadata": {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "client": "A2A Agentic Client"
                }
            }
        }
        
        try:
            async with self.client.stream(
                "POST", 
                f"{self.base_url}/a2a/tasks/sendSubscribe", 
                json=payload,
                headers={"Accept": "text/event-stream"}
            ) as response:
                response.raise_for_status()
                
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        try:
                            event_data = json.loads(line[6:])  # Remove "data: " prefix
                            yield event_data
                        except json.JSONDecodeError:
                            continue
                            
        except Exception as e:
            yield {
                "jsonrpc": "2.0",
                "method": "error",
                "params": {
                    "taskId": task_id,
                    "error": {
                        "code": -32603,
                        "message": f"Streaming failed: {str(e)}"
                    }
                }
            }
    
    async def get_task(self, task_id: str) -> Dict[str, Any]:
        """Get task status using A2A protocol"""
        payload = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tasks/get",
            "params": {
                "id": task_id
            }
        }
        
        try:
            response = await self.client.post(f"{self.base_url}/a2a/tasks/get", json=payload)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "error": {
                    "code": -32603,
                    "message": f"Request failed: {str(e)}"
                }
            }
    
    async def cancel_task(self, task_id: str) -> Dict[str, Any]:
        """Cancel task using A2A protocol"""
        payload = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tasks/cancel",
            "params": {
                "id": task_id
            }
        }
        
        try:
            response = await self.client.post(f"{self.base_url}/a2a/tasks/cancel", json=payload)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "error": {
                    "code": -32603,
                    "message": f"Request failed: {str(e)}"
                }
            }

# Workflow Functions

async def sequential_workflow_a2a():
    """Main A2A workflow: User -> DeepSearch -> BlogPost Generator"""
    print("🚀 Starting A2A Sequential Workflow")
    print("=" * 80)
    
    # Get topic from user
    topic = input("📝 Enter a topic for research and blog generation: ").strip()
    if not topic:
        topic = "The future of sustainable energy technologies"
        print(f"No topic entered. Using default: {topic}")
    
    session_id = str(uuid.uuid4())
    
    print(f"\n🔍 Step 1: Discovering and researching topic: '{topic}'")
    print("-" * 60)
    
    # Step 1: Communicate with DeepSearch Agent
    async with A2AClient("http://localhost:8003") as deepsearch_client:
        # Discover agent capabilities
        agent_card = await deepsearch_client.discover_agent()
        if agent_card:
            print(f"✅ Discovered DeepSearch Agent: {agent_card.get('name', 'Unknown')}")
            print(f"📋 Skills: {[skill['name'] for skill in agent_card.get('skills', [])]}")
        
        # Create research message
        research_message = Message(
            role="user",
            parts=[
                asdict(TextPart(text=topic)),
                asdict(DataPart(data={
                    "task_type": "research",
                    "topic": topic,
                    "requirements": [
                        "comprehensive_analysis",
                        "web_scraping",
                        "source_citation",
                        "data_synthesis"
                    ]
                }))
            ]
        )
        
        # Send research task
        research_task_id = f"research_{uuid.uuid4()}"
        research_result = await deepsearch_client.send_task(
            task_id=research_task_id,
            message=research_message,
            session_id=session_id
        )
        
        if "error" in research_result:
            print(f"❌ Research failed: {research_result['error']['message']}")
            return
        
        # Extract research content
        task_data = research_result.get("result", {})
        artifacts = task_data.get("artifacts", [])
        
        if not artifacts:
            print("❌ No research results received")
            return
        
        research_content = ""
        for artifact in artifacts:
            for part in artifact.get("parts", []):
                if part.get("type") == "text":
                    research_content += part.get("text", "")
        
        print("✅ Research completed!")
        print(f"📊 Research length: {len(research_content)} characters")
        print(f"📋 Preview: {research_content[:200]}...")
    
    print(f"\n📝 Step 2: Generating blog post from research data")
    print("-" * 60)
    
    # Step 2: Communicate with BlogPost Generator Agent
    async with A2AClient("http://localhost:8004") as blogpost_client:
        # Discover agent capabilities
        agent_card = await blogpost_client.discover_agent()
        if agent_card:
            print(f"✅ Discovered BlogPost Agent: {agent_card.get('name', 'Unknown')}")
            print(f"📋 Skills: {[skill['name'] for skill in agent_card.get('skills', [])]}")
        
        # Create blog generation message
        blog_message = Message(
            role="user",
            parts=[
                asdict(TextPart(text=research_content)),
                asdict(DataPart(data={
                    "task_type": "blog_generation",
                    "topic": topic,
                    "research_content": research_content,
                    "requirements": [
                        "seo_optimization",
                        "markdown_format",
                        "professional_tone",
                        "comprehensive_structure"
                    ]
                }))
            ]
        )
        
        # Send blog generation task
        blog_task_id = f"blog_{uuid.uuid4()}"
        blog_result = await blogpost_client.send_task(
            task_id=blog_task_id,
            message=blog_message,
            session_id=session_id
        )
        
        if "error" in blog_result:
            print(f"❌ Blog generation failed: {blog_result['error']['message']}")
            return
        
        # Process blog results
        task_data = blog_result.get("result", {})
        artifacts = task_data.get("artifacts", [])
        
        print("✅ Blog post generated!")
        
        # Display results
        for artifact in artifacts:
            artifact_name = artifact.get("name", "Unknown")
            artifact_desc = artifact.get("description", "")
            
            print(f"\n📄 Artifact: {artifact_name}")
            print(f"📝 Description: {artifact_desc}")
            
            for part in artifact.get("parts", []):
                if part.get("type") == "text":
                    content = part.get("text", "")
                    print(f"📋 Preview: {content[:300]}...")
                elif part.get("type") == "data":
                    data = part.get("data", {})
                    if "title" in data:
                        print(f"🎯 Title: {data['title']}")
                    if "word_count" in data:
                        print(f"📊 Word Count: {data['word_count']}")
                    if "filename" in data:
                        print(f"💾 File: {data['filename']}")
                elif part.get("type") == "file":
                    file_info = part.get("file", {})
                    print(f"📁 File: {file_info.get('name', 'Unknown')}")
                    print(f"📄 Type: {file_info.get('mimeType', 'Unknown')}")
    
    print("\n" + "=" * 80)
    print("🎉 A2A Sequential workflow completed successfully!")

async def streaming_workflow_a2a():
    """Streaming A2A workflow with real-time updates"""
    print("🚀 Starting A2A Streaming Workflow")
    print("=" * 80)
    
    topic = input("📝 Enter a topic for research and blog generation: ").strip()
    if not topic:
        topic = "Latest developments in quantum computing"
        print(f"No topic entered. Using default: {topic}")
    
    session_id = str(uuid.uuid4())
    
    print(f"\n🔍 Step 1: Streaming research for: '{topic}'")
    print("-" * 60)
    
    # Step 1: Stream research from DeepSearch Agent
    research_content = ""
    async with A2AClient("http://localhost:8003") as deepsearch_client:
        research_message = Message(
            role="user",
            parts=[asdict(TextPart(text=topic))]
        )
        
        research_task_id = f"research_stream_{uuid.uuid4()}"
        
        async for event in deepsearch_client.send_task_subscribe(
            task_id=research_task_id,
            message=research_message,
            session_id=session_id
        ):
            method = event.get("method")
            params = event.get("params", {})
            
            if method == "taskStatusUpdate":
                status = params.get("status")
                print(f"🔄 Research Status: {status}")
            elif method == "taskArtifactUpdate":
                artifact = params.get("artifact", {})
                artifact_name = artifact.get("name", "")
                
                if artifact_name == "progress_update":
                    for part in artifact.get("parts", []):
                        if part.get("type") == "text":
                            print(f"📋 {part.get('text', '')}")
                elif artifact_name == "research_report":
                    for part in artifact.get("parts", []):
                        if part.get("type") == "text":
                            research_content = part.get("text", "")
                            print(f"✅ Research completed! ({len(research_content)} chars)")
            elif method == "error":
                error = params.get("error", {})
                print(f"❌ Research Error: {error.get('message', 'Unknown error')}")
                return
    
    if not research_content:
        print("❌ No research content received")
        return
    
    print(f"\n📝 Step 2: Streaming blog generation")
    print("-" * 60)
    
    # Step 2: Stream blog generation from BlogPost Agent
    async with A2AClient("http://localhost:8004") as blogpost_client:
        blog_message = Message(
            role="user",
            parts=[
                asdict(TextPart(text=research_content)),
                asdict(DataPart(data={"topic": topic}))
            ]
        )
        
        blog_task_id = f"blog_stream_{uuid.uuid4()}"
        
        async for event in blogpost_client.send_task_subscribe(
            task_id=blog_task_id,
            message=blog_message,
            session_id=session_id
        ):
            method = event.get("method")
            params = event.get("params", {})
            
            if method == "taskStatusUpdate":
                status = params.get("status")
                print(f"🔄 Blog Status: {status}")
            elif method == "taskArtifactUpdate":
                artifact = params.get("artifact", {})
                artifact_name = artifact.get("name", "")
                
                if artifact_name == "progress_update":
                    for part in artifact.get("parts", []):
                        if part.get("type") == "text":
                            print(f"📋 {part.get('text', '')}")
                elif artifact_name in ["blog_post_content", "markdown_file"]:
                    print(f"✅ {artifact.get('description', 'Content generated')}")
                    for part in artifact.get("parts", []):
                        if part.get("type") == "data":
                            data = part.get("data", {})
                            if "title" in data:
                                print(f"🎯 Title: {data['title']}")
                            if "filename" in data:
                                print(f"💾 File: {data['filename']}")
            elif method == "error":
                error = params.get("error", {})
                print(f"❌ Blog Error: {error.get('message', 'Unknown error')}")
                return
    
    print("\n" + "=" * 80)
    print("🎉 A2A Streaming workflow completed!")

async def test_deepsearch_a2a():
    """Test DeepSearch agent independently using A2A protocol"""
    print("🔍 Testing DeepSearch Agent (A2A Protocol)")
    print("-" * 60)
    
    topic = input("Enter a research topic: ").strip() or "Latest trends in artificial intelligence"
    
    async with A2AClient("http://localhost:8003") as client:
        # Discover agent
        agent_card = await client.discover_agent()
        if agent_card:
            print(f"✅ Agent: {agent_card.get('name')}")
            print(f"📝 Description: {agent_card.get('description')}")
            print(f"🔧 Capabilities: {list(agent_card.get('capabilities', {}).keys())}")
        
        # Send research task
        message = Message(
            role="user",
            parts=[asdict(TextPart(text=topic))]
        )
        
        task_id = f"test_research_{uuid.uuid4()}"
        result = await client.send_task(task_id, message)
        
        if "error" in result:
            print(f"❌ Error: {result['error']['message']}")
        else:
            task_data = result.get("result", {})
            print(f"✅ Status: {task_data.get('status')}")
            
            artifacts = task_data.get("artifacts", [])
            for artifact in artifacts:
                print(f"📄 {artifact.get('name', 'Result')}: {artifact.get('description', '')}")

async def test_blogpost_a2a():
    """Test BlogPost agent independently using A2A protocol"""
    print("📝 Testing BlogPost Generator Agent (A2A Protocol)")
    print("-" * 60)
    
    # Mock research data
    mock_research = """
    Research Topic: Artificial Intelligence in Healthcare

    Executive Summary:
    AI in healthcare is revolutionizing patient care through diagnostic imaging, 
    drug discovery, and personalized treatment plans. The market is expected to 
    reach $102 billion by 2025.

    Key Insights:
    - AI diagnostic tools show 94% accuracy in cancer detection
    - Machine learning reduces drug discovery time by 30%
    - Telemedicine adoption increased 3800% during pandemic

    Recent Developments:
    - FDA approved 130+ AI medical devices in 2023
    - Google's Med-PaLM achieves expert-level medical reasoning

    Sources: McKinsey Global Institute, Nature Medicine, FDA Medical Device Database
    """
    
    async with A2AClient("http://localhost:8004") as client:
        # Discover agent
        agent_card = await client.discover_agent()
        if agent_card:
            print(f"✅ Agent: {agent_card.get('name')}")
            print(f"📝 Description: {agent_card.get('description')}")
            print(f"🔧 Capabilities: {list(agent_card.get('capabilities', {}).keys())}")
        
        # Send blog generation task
        message = Message(
            role="user",
            parts=[
                asdict(TextPart(text=mock_research)),
                asdict(DataPart(data={"topic": "AI in Healthcare"}))
            ]
        )
        
        task_id = f"test_blog_{uuid.uuid4()}"
        result = await client.send_task(task_id, message)
        
        if "error" in result:
            print(f"❌ Error: {result['error']['message']}")
        else:
            task_data = result.get("result", {})
            print(f"✅ Status: {task_data.get('status')}")
            
            artifacts = task_data.get("artifacts", [])
            for artifact in artifacts:
                print(f"📄 {artifact.get('name', 'Result')}: {artifact.get('description', '')}")

async def main():
    """Main function with different A2A demo modes"""
    print("🤖 A2A Protocol Agentic Client")
    print("=" * 50)
    
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()
        
        if mode == "sequential":
            await sequential_workflow_a2a()
        elif mode == "streaming":
            await streaming_workflow_a2a()
        elif mode == "deepsearch":
            await test_deepsearch_a2a()
        elif mode == "blogpost":
            await test_blogpost_a2a()
        else:
            print("Usage: python agentic_client_a2a.py [sequential|streaming|deepsearch|blogpost]")
            print("  sequential - Main workflow: Topic -> DeepSearch -> BlogPost (RECOMMENDED)")
            print("  streaming  - Same workflow with real-time streaming updates")
            print("  deepsearch - Test DeepSearch agent only")
            print("  blogpost   - Test BlogPost generator only")
    else:
        # Default: run the main sequential workflow
        print("🧪 Running A2A sequential workflow...")
        await sequential_workflow_a2a()

if __name__ == "__main__":
    asyncio.run(main()) 