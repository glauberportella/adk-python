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
from typing import Any, Dict, List, Optional
from typing import TYPE_CHECKING

from typing_extensions import override

from google.adk.memory import BaseMemoryService
from google.adk.memory import SearchMemoryResponse
from google.adk.memory import MemoryEntry
from google.genai import types # Used for Content object structure

from .open_memory_client import OpenMemoryClient

if TYPE_CHECKING:
  from google.adk.sessions.session import Session

logger = logging.getLogger('google_adk.' + __name__)


class OpenMemoryMemoryService(BaseMemoryService):
    """Service integrating OpenMemory with ADK.
    
    This service bridges the ADK with OpenMemory backend for memory operations.
    It uses the provided OpenMemoryClient for HTTP communication.
    """
    
    def __init__(
        self,
        url: str,
        api_key: Optional[str] = None,
        timeout: float = 30.0
    ):
        """Initialize OpenMemory service
        
        Args:
            url: Base URL for OpenMemory backend.
            api_key: API key for OpenMemory.
            timeout: Request timeout in seconds.
        """
        # Initialize parent BaseMemoryService
        super().__init__()
        
        self.client = OpenMemoryClient(
            base_url=url,
            api_key=api_key,
            timeout=timeout
        )
        self._initialized = False
    
    async def initialize(self) -> bool:
        """Check if OpenMemory backend is available and initialize the service."""
        try:
            is_healthy = await self.client.health_check()
            if is_healthy:
                self._initialized = True
                logger.info("OpenMemory service initialized successfully.")
            else:
                logger.warning("OpenMemory health check failed.")
            return is_healthy
        except Exception as e:
            logger.error(f"Error during OpenMemory initialization: {e}")
            return False

    @override
    async def add_session_to_memory(self, session: Session) -> None:
        """Save session interactions to OpenMemory as episodic memories.
        
        Args:
            session: ADK session object with events.
        """
        if not self._initialized:
            logger.warning("OpenMemory not initialized, skipping memory save.")
            return
        
        user_id = session.user_id
        session_id = session.id
        
        # Extract events and add them to OpenMemory
        for event in session.events or []:
            # Skip if not content or if content is empty
            if not event.content or not event.content.parts:
                continue
            
            # Extract text from event content
            text_parts = [
                part.text for part in event.content.parts
                if part.text
            ]
            text = " ".join(text_parts)
            
            if not text:
                continue
            
            # Determine role and sector
            role = event.author
            sector = "episodic" # Defaulting to episodic for session events
            
            # Create memory content
            # Using the full text, OpenMemoryClient can handle truncation if needed
            memory_content = f"[{role.capitalize()}] {text}"
            
            # Store in OpenMemory
            try:
                memory_id = await self.client.add_memory(
                    content=memory_content,
                    user_id=user_id,
                    sector=sector,
                    tags=["session", session_id, role],
                    metadata={
                        "session_id": session_id,
                        "author": event.author,
                        "timestamp": event.created_at.isoformat() if hasattr(event, 'created_at') else None
                    }
                )
                logger.debug(f"Memory saved with ID: {memory_id}")
            except Exception as e:
                logger.error(f"Error adding memory for session {session_id}: {e}")

    @override
    async def search_memory(
        self, *, app_name: str, user_id: str, query: str
    ) -> SearchMemoryResponse:
        """Search memories semantically in OpenMemory.
        
        Args:
            app_name: The application name (not directly used by OpenMemoryClient,
                      but kept for BaseMemoryService compatibility).
            user_id: User ID.
            query: Search query.
            
        Returns:
            A SearchMemoryResponse object containing a list of MemoryEntry objects.
        """
        if not self._initialized:
            logger.warning("OpenMemory not initialized, returning empty results.")
            return SearchMemoryResponse(memories=[])
        
        try:
            # OpenMemoryClient's query_memories returns a list of dicts
            # We can set k (number of results) to a default value, e.g., 5
            results: List[Dict[str, Any]] = await self.client.query_memories(
                query=query,
                user_id=user_id,
                k=5, # Default to 5 results
                sectors=["semantic", "episodic"] # Search in common sectors
            )
            
            memory_entries: List[MemoryEntry] = []
            for result in results:
                # The 'content' field from OpenMemory is the memory text
                memory_text = result.get("content", "")
                memory_timestamp = result.get("timestamp") # Assuming OpenMemory returns a timestamp
                
                # Convert OpenMemory result to ADK's MemoryEntry
                memory_entries.append(
                    MemoryEntry(
                        # OpenMemory memories are facts/statements, we can treat them as 'user' facts
                        author='user', 
                        content=types.Content(
                            parts=[types.Part(text=memory_text)],
                            role='user',
                        ),
                        timestamp=memory_timestamp,
                    )
                )
            
            logger.debug(f"Found {len(memory_entries)} memories for query: {query}")
            return SearchMemoryResponse(memories=memory_entries)
        except Exception as e:
            logger.error(f"Error searching memory for user {user_id}: {e}")
            return SearchMemoryResponse(memories=[])

    async def close(self):
        """Cleanup resources by closing the HTTP client."""
        await self.client.aclose()
        logger.info("OpenMemory client closed.")

# Helper function to check if an event should be filtered out,
# copied from VertexAiMemoryBankService for completeness, though
# the OpenMemory implementation handles filtering by checking for text content.
def _should_filter_out_event(content: types.Content) -> bool:
  """Returns whether the event should be filtered out."""
  if not content or not content.parts:
    return True
  for part in content.parts:
    if part.text or part.inline_data or part.file_data:
      return False
  return True
