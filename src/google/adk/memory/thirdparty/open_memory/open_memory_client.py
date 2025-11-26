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

import httpx
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger('google_adk.' + __name__)

class OpenMemoryClient:
    """HTTP client for OpenMemory backend"""
    
    def __init__(
        self,
        base_url: str = None,
        api_key: str = None,
        timeout: float = 30.0
    ):
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            headers=self._get_headers()
        )
    
    def _get_headers(self) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json"
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers
    
    async def health_check(self) -> bool:
        """Check if OpenMemory server is healthy"""
        try:
            resp = await self.client.get("/health")
            return resp.status_code == 200
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False
    
    async def add_memory(
        self,
        content: str,
        user_id: str,
        sector: str = "semantic",
        tags: List[str] = None,
        metadata: Dict[str, Any] = None
    ) -> str:
        """Add a new memory"""
        payload = {
            "content": content,
            "user_id": user_id,
            "sector": sector,
            "tags": tags or [],
            "metadata": metadata or {}
        }
        resp = await self.client.post("/memory/add", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data.get("id")
    
    async def query_memories(
        self,
        query: str,
        user_id: str,
        k: int = 5,
        filters: Dict[str, Any] = None,
        sectors: List[str] = None
    ) -> List[Dict[str, Any]]:
        """Query memories by semantic similarity"""
        payload = {
            "query": query,
            "user_id": user_id,
            "k": k,
            "filters": filters or {},
        }
        if sectors:
            payload["sectors"] = sectors
        
        resp = await self.client.post("/memory/query", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data.get("memories", [])
    
    async def get_memory(self, memory_id: str, user_id: str) -> Optional[Dict]:
        """Get a specific memory"""
        resp = await self.client.get(
            f"/memory/{memory_id}",
            params={"user_id": user_id}
        )
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()
    
    async def reinforce_memory(
        self,
        memory_id: str,
        user_id: str,
        boost: float = 0.1
    ) -> bool:
        """Boost memory salience (strengthen memory)"""
        payload = {
            "user_id": user_id,
            "boost": boost
        }
        resp = await self.client.post(f"/memory/{memory_id}/reinforce", json=payload)
        resp.raise_for_status()
        return True
    
    async def delete_memory(self, memory_id: str, user_id: str) -> bool:
        """Delete a memory"""
        resp = await self.client.delete(
            f"/memory/{memory_id}",
            params={"user_id": user_id}
        )
        resp.raise_for_status()
        return True
    
    async def list_memories(
        self,
        user_id: str,
        limit: int = 20,
        offset: int = 0,
        sector: str = None
    ) -> List[Dict]:
        """List recent memories for user"""
        params = {
            "user_id": user_id,
            "limit": limit,
            "offset": offset
        }
        if sector:
            params["sector"] = sector
        
        resp = await self.client.get("/memory/list", params=params)
        resp.raise_for_status()
        data = resp.json()
        return data.get("memories", [])
    
    async def get_user_summary(self, user_id: str) -> Optional[Dict]:
        """Get user memory summary"""
        resp = await self.client.get(f"/users/{user_id}/summary")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()
    
    async def close(self):
        """Close HTTP client"""
        await self.client.aclose()
