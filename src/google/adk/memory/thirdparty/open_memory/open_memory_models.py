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

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Any, Optional

"""Data models for OpenMemory integration"""

@dataclass
class OpenMemoryMemory:
    """Single memory object from OpenMemory"""
    id: str
    content: str
    user_id: str
    sector: str  # semantic, episodic, procedural, emotional, reflective
    created_at: datetime
    updated_at: datetime
    salience: float  # 0-1, importance score
    recency: float  # 0-1, how recent
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OpenMemoryMemoryQuery:
    """Request to query memories"""
    query: str
    user_id: str
    k: int = 5
    filters: Dict[str, Any] = field(default_factory=dict)
    sectors: Optional[List[str]] = None  # Filter by sectors


@dataclass
class OpenMemoryMemoryAdd:
    """Request to add memory"""
    content: str
    user_id: str
    sector: str = "semantic"
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OpenMemoryMemorySummary:
    """User memory summary from OpenMemory"""
    user_id: str
    total_memories: int
    sectors: Dict[str, int]  # count per sector
    last_updated: datetime
    summary: str
