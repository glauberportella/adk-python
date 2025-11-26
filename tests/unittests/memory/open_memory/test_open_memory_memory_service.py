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

from datetime import datetime
from unittest import mock
import pytest

# Mocking the ADK components and the client
# In a real ADK project, these would be proper imports
class MockSession:
    def __init__(self, app_name, user_id, id, events=None):
        self.app_name = app_name
        self.user_id = user_id
        self.id = id
        self.events = events or []

class MockEvent:
    def __init__(self, author, content=None, created_at=None):
        self.author = author
        self.content = content
        self.created_at = created_at or datetime.now()

class MockContent:
    def __init__(self, parts=None):
        self.parts = parts or []

class MockPart:
    def __init__(self, text=None):
        self.text = text

# Mocking the OpenMemoryClient
class MockOpenMemoryClient:
    def __init__(self, *args, **kwargs):
        self.health_check = mock.AsyncMock(return_value=True)
        self.add_memory = mock.AsyncMock(return_value="mem-123")
        self.query_memories = mock.AsyncMock(return_value=[])
        self.aclose = mock.AsyncMock()

# Mocking the ADK imports
with mock.patch('open_memory_memory_service.OpenMemoryClient', MockOpenMemoryClient):
    # We need to import the service after mocking its dependency
    from open_memory_memory_service import OpenMemoryMemoryService
    from open_memory_memory_service import types # Re-using the types from the original file

MOCK_APP_NAME = 'test-app'
MOCK_USER_ID = 'test-user'
MOCK_SESSION_ID = 'session-456'

MOCK_SESSION = MockSession(
    app_name=MOCK_APP_NAME,
    user_id=MOCK_USER_ID,
    id=MOCK_SESSION_ID,
    events=[
        MockEvent(
            author='user',
            created_at=datetime(2025, 1, 1, 10, 0, 0),
            content=MockContent(parts=[MockPart(text='Hello, how are you?')]),
        ),
        MockEvent(
            author='agent',
            created_at=datetime(2025, 1, 1, 10, 0, 5),
            content=MockContent(parts=[MockPart(text='I am an agent.')]),
        ),
        # Event with no text content, should be ignored
        MockEvent(
            author='user',
            content=MockContent(parts=[MockPart(text=None)]),
        ),
    ],
)

@pytest.fixture
def memory_service():
    """Fixture to create an OpenMemoryMemoryService instance with a mocked client."""
    service = OpenMemoryMemoryService(url='http://test-openmemory.com')
    # Manually set initialized to True for most tests
    service._initialized = True
    return service

@pytest.fixture
def mock_client(memory_service):
    """Fixture to get the mocked OpenMemoryClient instance."""
    return memory_service.client

@pytest.mark.asyncio
async def test_initialize_success(memory_service, mock_client):
    memory_service._initialized = False # Reset for this test
    mock_client.health_check.return_value = True
    
    result = await memory_service.initialize()
    
    assert result is True
    assert memory_service._initialized is True
    mock_client.health_check.assert_called_once()

@pytest.mark.asyncio
async def test_initialize_failure(memory_service, mock_client):
    memory_service._initialized = False # Reset for this test
    mock_client.health_check.return_value = False
    
    result = await memory_service.initialize()
    
    assert result is False
    assert memory_service._initialized is False

@pytest.mark.asyncio
async def test_add_session_to_memory_uninitialized(memory_service, mock_client):
    memory_service._initialized = False
    await memory_service.add_session_to_memory(MOCK_SESSION)
    mock_client.add_memory.assert_not_called()

@pytest.mark.asyncio
async def test_add_session_to_memory_success(memory_service, mock_client):
    await memory_service.add_session_to_memory(MOCK_SESSION)
    
    # Should be called twice (one for user, one for agent)
    assert mock_client.add_memory.call_count == 2
    
    # Check the first call (user event)
    user_call = mock_client.add_memory.call_args_list[0]
    assert user_call.kwargs['content'] == '[User] Hello, how are you?'
    assert user_call.kwargs['user_id'] == MOCK_USER_ID
    assert user_call.kwargs['sector'] == 'episodic'
    assert user_call.kwargs['tags'] == ['session', MOCK_SESSION_ID, 'user']
    assert user_call.kwargs['metadata']['author'] == 'user'
    
    # Check the second call (agent event)
    agent_call = mock_client.add_memory.call_args_list[1]
    assert agent_call.kwargs['content'] == '[Agent] I am an agent.'
    assert agent_call.kwargs['user_id'] == MOCK_USER_ID
    assert agent_call.kwargs['sector'] == 'episodic'
    assert agent_call.kwargs['tags'] == ['session', MOCK_SESSION_ID, 'agent']
    assert agent_call.kwargs['metadata']['author'] == 'agent'

@pytest.mark.asyncio
async def test_search_memory_uninitialized(memory_service, mock_client):
    memory_service._initialized = False
    result = await memory_service.search_memory(
        app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='test query'
    )
    assert result.memories == []
    mock_client.query_memories.assert_not_called()

@pytest.mark.asyncio
async def test_search_memory_success(memory_service, mock_client):
    mock_om_results = [
        {
            "id": "om-1",
            "content": "The user likes coffee.",
            "timestamp": datetime(2025, 1, 10, 12, 0, 0).isoformat(),
            "user_id": MOCK_USER_ID
        }
    ]
    mock_client.query_memories.return_value = mock_om_results
    
    result = await memory_service.search_memory(
        app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='coffee'
    )
    
    mock_client.query_memories.assert_called_once_with(
        query='coffee',
        user_id=MOCK_USER_ID,
        k=5,
        sectors=['semantic', 'episodic']
    )
    
    assert len(result.memories) == 1
    memory_entry = result.memories[0]
    assert memory_entry.author == 'user'
    assert memory_entry.content.parts[0].text == 'The user likes coffee.'
    assert memory_entry.timestamp == mock_om_results[0]['timestamp']

@pytest.mark.asyncio
async def test_search_memory_empty_results(memory_service, mock_client):
    mock_client.query_memories.return_value = []
    
    result = await memory_service.search_memory(
        app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='empty query'
    )
    
    assert result.memories == []

@pytest.mark.asyncio
async def test_close_success(memory_service, mock_client):
    await memory_service.close()
    mock_client.aclose.assert_called_once()

# We can add tests for reinforce_memory, delete_memory, and get_summary if they were implemented
# in the final version of open_memory_memory_service.py.
# Based on the ADK needs, only add_session_to_memory and search_memory are @override.
# Mocking the additional methods for completeness
class MockOpenMemoryClientFull(MockOpenMemoryClient):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.get_user_summary = mock.AsyncMock(return_value={"summary": "User summary."})
        self.reinforce_memory = mock.AsyncMock(return_value=True)
        self.delete_memory = mock.AsyncMock(return_value=True)

# Re-mocking the service with the full client
with mock.patch('open_memory_memory_service.OpenMemoryClient', MockOpenMemoryClientFull):
    from open_memory_memory_service import OpenMemoryMemoryService as OpenMemoryMemoryServiceFull

@pytest.fixture
def memory_service_full():
    """Fixture to create an OpenMemoryMemoryService instance with a fully mocked client."""
    service = OpenMemoryMemoryServiceFull(url='http://test-openmemory.com')
    service._initialized = True
    return service

@pytest.fixture
def mock_client_full(memory_service_full):
    """Fixture to get the fully mocked OpenMemoryClient instance."""
    return memory_service_full.client

@pytest.mark.asyncio
async def test_get_summary_success(memory_service_full, mock_client_full):
    result = await memory_service_full.get_summary(MOCK_USER_ID)
    assert result == "User summary."
    mock_client_full.get_user_summary.assert_called_once_with(MOCK_USER_ID)

@pytest.mark.asyncio
async def test_get_summary_uninitialized(memory_service_full, mock_client_full):
    memory_service_full._initialized = False
    result = await memory_service_full.get_summary(MOCK_USER_ID)
    assert result == ""
    mock_client_full.get_user_summary.assert_not_called()

@pytest.mark.asyncio
async def test_reinforce_memory_success(memory_service_full, mock_client_full):
    await memory_service_full.reinforce_memory("mem-123", MOCK_USER_ID, boost=0.5)
    mock_client_full.reinforce_memory.assert_called_once_with("mem-123", MOCK_USER_ID, 0.5)

@pytest.mark.asyncio
async def test_delete_memory_success(memory_service_full, mock_client_full):
    await memory_service_full.delete_memory("mem-123", MOCK_USER_ID)
    mock_client_full.delete_memory.assert_called_once_with("mem-123", MOCK_USER_ID)
