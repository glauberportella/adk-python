# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import logging
from typing import List, Dict, Any, Optional
from typing_extensions import override
from google.adk.memory import BaseMemoryService
from .open_memory_client import OpenMemoryClient

logger = logging.getLogger('google_adk.' + __name__)

class OpenMemoryMemoryService(BaseMemoryService):
    """Service integrating OpenMemory with ADK
    
    Inherits from BaseMemoryService to provide ADK-compatible memory interface.
    
    This service bridges the ADK agent with OpenMemory backend for:
    - Semantic memory (facts, knowledge)
    - Episodic memory (conversations, events)
    - Procedural memory (skills, behaviors)
    - Emotional memory (sentiments, reactions)
    - Reflective memory (reasoning, insights)
    """
    
    def __init__(
        self,
        openmemory_url: str = None,
        openmemory_api_key: str = None,
        timeout: Optional[float] = 30
    ):
        """Initialize OpenMemory service
        
        Calls parent BaseMemoryService.__init__() to ensure proper ADK integration.
        
        Args:
            openmemory_url: Base URL for OpenMemory backend
            openmemory_api_key: API key for OpenMemory
        """
        # Initialize parent BaseMemoryService
        super().__init__()
        
        self.client = OpenMemoryClient(
            base_url=openmemory_url,
            api_key=openmemory_api_key,
            timeout=timeout
        )
        self._initialized = False
    
    async def initialize(self) -> bool:
        """Check if OpenMemory backend is available"""
        try:
            is_healthy = await self.client.health_check()
            if is_healthy:
                self._initialized = True
            else:
                # TODO: throws an exception?
                logger.warning()
                pass
            return is_healthy
        except Exception as e:
            return False
    
    @override
    async def add_session_to_memory(self, session) -> None:
        """Save session interactions to OpenMemory as episodic memories
        
        Args:
            session: ADK session object with events
        """
        if not self._initialized:
            logger.warning("OpenMemory not initialized, skipping memory save")
            return
        
        user_id = session.user_id
        session_id = session.id
        
        # Extract Q&A from session.events
        for i, event in enumerate(session.events or []):
            # Skip if not content
            if not event.content or not hasattr(event.content, 'parts'):
                continue
            
            # Extract text from event
            text_parts = [
                part.text for part in event.content.parts
                if hasattr(part, 'text') and part.text
            ]
            text = " ".join(text_parts)
            
            if not text:
                continue
            
            # Determine sector based on author
            if event.author == "user":
                sector = "episodic"  # User question
                role = "User"
            else:
                sector = "episodic"  # Agent response
                role = "Agent"
            
            # Create memory content
            memory_content = f"[{role}] {text[:500]}"  # Truncate to 500 chars
            
            # Store in OpenMemory
            try:
                memory_id = await self.client.add_memory(
                    content=memory_content,
                    user_id=user_id,
                    sector=sector,
                    tags=["session", session_id],
                    metadata={
                        "session_id": session_id,
                        "author": event.author,
                        "timestamp": event.created_at.isoformat() if hasattr(event, 'created_at') else None
                    }
                )
                logger.debug(f"Memory saved: {memory_id}")
            except Exception as e:
                logger.error(f"Error adding memory: {e}")
    
    @override
    async def search_memory(
        self,
        query: str,
        user_id: str,
        k: int = 5,
        filters: Dict[str, Any] = None,
        sectors: List[str] = None
    ) -> List[Dict[str, Any]]:
        """Search memories semantically
        
        Args:
            query: Search query
            user_id: User ID
            k: Number of results
            filters: Optional filters
            sectors: Optional list of sectors to search in
            
        Returns:
            List of memory objects
        """
        if not self._initialized:
            logger.warning("OpenMemory not initialized, returning empty results")
            return []
        
        try:
            results = await self.client.query_memories(
                query=query,
                user_id=user_id,
                k=k,
                filters=filters,
                sectors=sectors
            )
            logger.debug(f"Found {len(results)} memories for query: {query}")
            return results
        except Exception as e:
            logger.error(f"Error searching memory: {e}")
            return []
    
    async def get_summary(self, user_id: str) -> str:
        """Get user memory summary
        
        Args:
            user_id: User ID
            
        Returns:
            Summary text
        """
        if not self._initialized:
            return ""
        
        try:
            summary_data = await self.client.get_user_summary(user_id)
            if summary_data:
                return summary_data.get("summary", "")
            return ""
        except Exception as e:
            logger.error(f"Error getting summary: {e}")
            return ""
    
    async def reinforce_memory(
        self,
        memory_id: str,
        user_id: str,
        boost: float = 0.1
    ) -> None:
        """Strengthen a memory (increase salience)
        
        Args:
            memory_id: Memory ID
            user_id: User ID
            boost: Boost amount (0-1)
        """
        if not self._initialized:
            return
        
        try:
            await self.client.reinforce_memory(memory_id, user_id, boost)
            logger.debug(f"Memory reinforced: {memory_id}")
        except Exception as e:
            logger.error(f"Error reinforcing memory: {e}")
    
    async def delete_memory(self, memory_id: str, user_id: str) -> None:
        """Delete a memory
        
        Args:
            memory_id: Memory ID
            user_id: User ID
        """
        if not self._initialized:
            return
        
        try:
            await self.client.delete_memory(memory_id, user_id)
            logger.debug(f"Memory deleted: {memory_id}")
        except Exception as e:
            logger.error(f"Error deleting memory: {e}")
    
    async def health_check(self) -> bool:
        """Check if OpenMemory backend is healthy"""
        return await self.client.health_check()
    
    async def close(self):
        """Cleanup resources"""
        await self.client.close()
