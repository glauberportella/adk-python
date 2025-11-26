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

from unittest import mock
import pytest
import requests
from requests import exceptions as requests_exceptions

from google.adk.memory.open_memory.open_memory_client import OpenMemoryClient

# Mock the synchronous execution runner from anyio
@pytest.fixture(autouse=True)
def mock_anyio_run_sync():
    """Mocks anyio.to_thread.run_sync to execute the synchronous function directly."""
    with mock.patch('anyio.to_thread.run_sync', side_effect=lambda func, *args, **kwargs: func(*args, **kwargs)) as m:
        yield m

@pytest.fixture
def mock_requests_session():
    """Mocks the requests.Session object and its methods."""
    with mock.patch('requests.Session') as MockSession:
        mock_session = MockSession.return_value
        yield mock_session

@pytest.fixture
def client(mock_requests_session):
    """Fixture to create an OpenMemoryClient instance."""
    return OpenMemoryClient(
        base_url='http://test-openmemory.com',
        api_key='test-key',
        timeout=5.0
    )

@pytest.fixture
def mock_response():
    """Fixture to create a mock requests.Response object."""
    response = mock.MagicMock(spec=requests.Response)
    response.raise_for_status.return_value = None
    return response

@pytest.mark.asyncio
async def test_client_initialization(mock_requests_session):
    client = OpenMemoryClient(base_url='http://test.com', api_key='key123')
    
    # Check if Session was created
    mock_requests_session.assert_called_once()
    
    # Check if headers were set correctly
    expected_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": "Bearer key123"
    }
    mock_requests_session.return_value.headers.update.assert_called_once_with(expected_headers)
    assert client.base_url == 'http://test.com'

@pytest.mark.asyncio
async def test_health_check_success(client, mock_requests_session, mock_response):
    mock_response.status_code = 200
    mock_requests_session.get.return_value = mock_response
    
    result = await client.health_check()
    
    assert result is True
    client.session.get.assert_called_once_with(
        'http://test-openmemory.com/health',
        timeout=5.0
    )

@pytest.mark.asyncio
async def test_health_check_failure(client, mock_requests_session, mock_response):
    mock_response.status_code = 500
    mock_requests_session.get.return_value = mock_response
    
    result = await client.health_check()
    
    assert result is False

@pytest.mark.asyncio
async def test_health_check_exception(client, mock_requests_session):
    mock_requests_session.get.side_effect = requests_exceptions.ConnectionError
    
    result = await client.health_check()
    
    assert result is False

@pytest.mark.asyncio
async def test_add_memory_success(client, mock_requests_session, mock_response):
    mock_response.json.return_value = {"id": "mem-123"}
    mock_requests_session.post.return_value = mock_response
    
    content = "Test memory content"
    user_id = "user-abc"
    
    memory_id = await client.add_memory(
        content=content,
        user_id=user_id,
        sector="semantic",
        tags=["tag1", "tag2"],
        metadata={"key": "value"}
    )
    
    assert memory_id == "mem-123"
    client.session.post.assert_called_once_with(
        'http://test-openmemory.com/memory/add',
        json={
            "content": content,
            "user_id": user_id,
            "sector": "semantic",
            "tags": ["tag1", "tag2"],
            "metadata": {"key": "value"}
        },
        timeout=5.0
    )

@pytest.mark.asyncio
async def test_query_memories_success(client, mock_requests_session, mock_response):
    mock_memories = [{"id": "m1", "content": "c1"}, {"id": "m2", "content": "c2"}]
    mock_response.json.return_value = {"memories": mock_memories}
    mock_requests_session.post.return_value = mock_response
    
    query = "What is the meaning of life?"
    user_id = "user-abc"
    
    results = await client.query_memories(
        query=query,
        user_id=user_id,
        k=2,
        filters={"sector": "episodic"},
        sectors=["episodic"]
    )
    
    assert results == mock_memories
    client.session.post.assert_called_once_with(
        'http://test-openmemory.com/memory/query',
        json={
            "query": query,
            "user_id": user_id,
            "k": 2,
            "filters": {"sector": "episodic"},
            "sectors": ["episodic"]
        },
        timeout=5.0
    )

@pytest.mark.asyncio
async def test_get_memory_found(client, mock_requests_session, mock_response):
    mock_memory = {"id": "m1", "content": "c1"}
    mock_response.status_code = 200
    mock_response.json.return_value = mock_memory
    mock_requests_session.get.return_value = mock_response
    
    result = await client.get_memory("m1", "user-abc")
    
    assert result == mock_memory
    client.session.get.assert_called_once_with(
        'http://test-openmemory.com/memory/m1',
        params={"user_id": "user-abc"},
        timeout=5.0
    )

@pytest.mark.asyncio
async def test_get_memory_not_found(client, mock_requests_session, mock_response):
    mock_response.status_code = 404
    mock_requests_session.get.return_value = mock_response
    
    result = await client.get_memory("m1", "user-abc")
    
    assert result is None

@pytest.mark.asyncio
async def test_reinforce_memory_success(client, mock_requests_session, mock_response):
    mock_response.status_code = 200
    mock_requests_session.post.return_value = mock_response
    
    result = await client.reinforce_memory("m1", "user-abc", boost=0.5)
    
    assert result is True
    client.session.post.assert_called_once_with(
        'http://test-openmemory.com/memory/m1/reinforce',
        json={"user_id": "user-abc", "boost": 0.5},
        timeout=5.0
    )

@pytest.mark.asyncio
async def test_delete_memory_success(client, mock_requests_session, mock_response):
    mock_response.status_code = 200
    mock_requests_session.delete.return_value = mock_response
    
    result = await client.delete_memory("m1", "user-abc")
    
    assert result is True
    client.session.delete.assert_called_once_with(
        'http://test-openmemory.com/memory/m1',
        params={"user_id": "user-abc"},
        timeout=5.0
    )

@pytest.mark.asyncio
async def test_list_memories_success(client, mock_requests_session, mock_response):
    mock_memories = [{"id": "m1", "content": "c1"}]
    mock_response.json.return_value = {"memories": mock_memories}
    mock_requests_session.get.return_value = mock_response
    
    results = await client.list_memories("user-abc", limit=10, offset=5, sector="semantic")
    
    assert results == mock_memories
    client.session.get.assert_called_once_with(
        'http://test-openmemory.com/memory/list',
        params={"user_id": "user-abc", "limit": 10, "offset": 5, "sector": "semantic"},
        timeout=5.0
    )

@pytest.mark.asyncio
async def test_get_user_summary_found(client, mock_requests_session, mock_response):
    mock_summary = {"summary": "User is a developer."}
    mock_response.status_code = 200
    mock_response.json.return_value = mock_summary
    mock_requests_session.get.return_value = mock_response
    
    result = await client.get_user_summary("user-abc")
    
    assert result == mock_summary
    client.session.get.assert_called_once_with(
        'http://test-openmemory.com/users/user-abc/summary',
        timeout=5.0
    )

@pytest.mark.asyncio
async def test_get_user_summary_not_found(client, mock_requests_session, mock_response):
    mock_response.status_code = 404
    mock_requests_session.get.return_value = mock_response
    
    result = await client.get_user_summary("user-abc")
    
    assert result is None

@pytest.mark.asyncio
async def test_close(client, mock_requests_session):
    await client.close()
    client.session.close.assert_called_once()
