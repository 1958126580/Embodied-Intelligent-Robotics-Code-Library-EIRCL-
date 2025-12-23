"""
Biographical Memory System
==========================

Implements long-term memory storage for Identity-Vita (IVA) systems,
including episodic memory, semantic memory, and autobiographical narrative.

Memory Types:
    - Episodic Memory: Specific events with temporal context
    - Semantic Memory: General knowledge and concepts
    - Procedural Memory: Skills and motor patterns
    - Autobiographical Memory: Self-referential life narrative

Key Features:
    - Content-addressable retrieval using vector similarity
    - Temporal indexing for episodic sequences
    - Consolidation from working memory to long-term
    - Forgetting curves based on usage and importance

Theoretical Foundation:
    The memory system is inspired by:
    - Tulving's distinction between episodic and semantic memory
    - Conway's Self-Memory System (SMS)
    - Complementary Learning Systems theory (hippocampus/neocortex)

Reference:
    Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
    Section 5.4: Memory Architecture for Conscious Robots.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, List, Dict, Any, Tuple, Union
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import heapq
import json
import hashlib
from abc import ABC, abstractmethod

# Vector operations
try:
    from scipy.spatial.distance import cosine, cdist
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


class MemoryType(Enum):
    """Types of memory in the biographical system."""
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    AUTOBIOGRAPHICAL = "autobiographical"
    WORKING = "working"


class EmotionalValence(Enum):
    """Emotional coloring of memories."""
    VERY_NEGATIVE = -2
    NEGATIVE = -1
    NEUTRAL = 0
    POSITIVE = 1
    VERY_POSITIVE = 2


@dataclass
class MemoryTrace:
    """
    A single memory trace in the biographical system.

    Represents a discrete memory unit with content, context,
    and metadata for retrieval and consolidation.

    Attributes:
        id: Unique identifier
        content: Main content embedding vector
        memory_type: Classification of memory type
        timestamp: Creation time
        last_accessed: Last retrieval time
        access_count: Number of times retrieved
        importance: Subjective importance score [0, 1]
        emotional_valence: Emotional coloring
        context: Contextual information (location, agents, etc.)
        associations: Links to other memory traces
        decay_rate: Rate of forgetting
        consolidated: Whether transferred to long-term storage
    """
    id: str
    content: np.ndarray
    memory_type: MemoryType
    timestamp: float
    last_accessed: float = field(default_factory=lambda: 0.0)
    access_count: int = 0
    importance: float = 0.5
    emotional_valence: EmotionalValence = EmotionalValence.NEUTRAL
    context: Dict[str, Any] = field(default_factory=dict)
    associations: List[str] = field(default_factory=list)
    decay_rate: float = 0.01
    consolidated: bool = False
    raw_data: Optional[Any] = None

    def __post_init__(self):
        if self.last_accessed == 0.0:
            self.last_accessed = self.timestamp

    def compute_strength(self, current_time: float) -> float:
        """
        Compute current memory strength based on forgetting curve.

        Uses the Ebbinghaus forgetting curve with modifications
        for importance and emotional valence.

        S(t) = S_0 * exp(-λt) * (1 + importance) * (1 + |valence|/2)
        """
        time_elapsed = current_time - self.last_accessed
        base_strength = np.exp(-self.decay_rate * time_elapsed)

        # Importance boost
        importance_factor = 1 + self.importance

        # Emotional memories are stronger
        emotion_factor = 1 + abs(self.emotional_valence.value) / 4

        # Access count boost (rehearsal effect)
        rehearsal_factor = 1 + np.log1p(self.access_count) / 10

        return base_strength * importance_factor * emotion_factor * rehearsal_factor

    def access(self, current_time: float) -> None:
        """Record an access (retrieval) of this memory."""
        self.access_count += 1
        self.last_accessed = current_time
        # Rehearsal reduces decay rate
        self.decay_rate *= 0.99

    def to_dict(self) -> Dict[str, Any]:
        """Serialize memory trace to dictionary."""
        return {
            'id': self.id,
            'content': self.content.tolist(),
            'memory_type': self.memory_type.value,
            'timestamp': self.timestamp,
            'last_accessed': self.last_accessed,
            'access_count': self.access_count,
            'importance': self.importance,
            'emotional_valence': self.emotional_valence.value,
            'context': self.context,
            'associations': self.associations,
            'decay_rate': self.decay_rate,
            'consolidated': self.consolidated,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'MemoryTrace':
        """Deserialize memory trace from dictionary."""
        return cls(
            id=data['id'],
            content=np.array(data['content'], dtype=np.float32),
            memory_type=MemoryType(data['memory_type']),
            timestamp=data['timestamp'],
            last_accessed=data['last_accessed'],
            access_count=data['access_count'],
            importance=data['importance'],
            emotional_valence=EmotionalValence(data['emotional_valence']),
            context=data['context'],
            associations=data['associations'],
            decay_rate=data['decay_rate'],
            consolidated=data['consolidated'],
        )


@dataclass
class EpisodicEvent:
    """
    A structured episodic event (what, where, when).

    Episodic memories are organized around events with
    rich contextual binding.

    Attributes:
        event_type: Category of event
        participants: Agents involved in the event
        location: Where the event occurred
        time_start: Event start time
        time_end: Event end time
        actions: Sequence of actions
        outcomes: Results of the event
        subjective_experience: First-person perspective data
    """
    event_type: str
    participants: List[str]
    location: str
    time_start: float
    time_end: float
    actions: List[Dict[str, Any]] = field(default_factory=list)
    outcomes: List[str] = field(default_factory=list)
    subjective_experience: Dict[str, Any] = field(default_factory=dict)

    def duration(self) -> float:
        """Event duration in seconds."""
        return self.time_end - self.time_start


class MemoryIndex:
    """
    Efficient indexing structure for memory retrieval.

    Provides:
    - Vector similarity search (content-addressable)
    - Temporal range queries
    - Type-based filtering
    - Association graph traversal
    """

    def __init__(self, embedding_dim: int = 256):
        """
        Initialize memory index.

        Args:
            embedding_dim: Dimension of content embeddings
        """
        self.embedding_dim = embedding_dim

        # Content vectors for similarity search
        self._embeddings: List[np.ndarray] = []
        self._memory_ids: List[str] = []

        # Temporal index
        self._temporal_index: Dict[str, float] = {}

        # Type index
        self._type_index: Dict[MemoryType, List[str]] = {
            t: [] for t in MemoryType
        }

        # Association graph
        self._associations: Dict[str, List[str]] = {}

    def add(self, memory: MemoryTrace) -> None:
        """Add a memory to the index."""
        self._embeddings.append(memory.content)
        self._memory_ids.append(memory.id)
        self._temporal_index[memory.id] = memory.timestamp
        self._type_index[memory.memory_type].append(memory.id)
        self._associations[memory.id] = memory.associations.copy()

    def remove(self, memory_id: str) -> None:
        """Remove a memory from the index."""
        if memory_id in self._memory_ids:
            idx = self._memory_ids.index(memory_id)
            self._embeddings.pop(idx)
            self._memory_ids.pop(idx)

        if memory_id in self._temporal_index:
            del self._temporal_index[memory_id]

        for mem_type in MemoryType:
            if memory_id in self._type_index[mem_type]:
                self._type_index[mem_type].remove(memory_id)

        if memory_id in self._associations:
            del self._associations[memory_id]

    def search_similar(
        self,
        query: np.ndarray,
        k: int = 10,
        memory_type: Optional[MemoryType] = None
    ) -> List[Tuple[str, float]]:
        """
        Find k most similar memories to query.

        Args:
            query: Query embedding vector
            k: Number of results
            memory_type: Optional filter by type

        Returns:
            List of (memory_id, similarity) tuples
        """
        if not self._embeddings:
            return []

        # Filter by type if specified
        if memory_type is not None:
            valid_ids = set(self._type_index[memory_type])
            indices = [
                i for i, mid in enumerate(self._memory_ids)
                if mid in valid_ids
            ]
            if not indices:
                return []
            embeddings = [self._embeddings[i] for i in indices]
            ids = [self._memory_ids[i] for i in indices]
        else:
            embeddings = self._embeddings
            ids = self._memory_ids

        # Compute similarities
        embeddings_array = np.array(embeddings)
        query_norm = query / (np.linalg.norm(query) + 1e-8)

        if SCIPY_AVAILABLE:
            distances = cdist([query_norm], embeddings_array, metric='cosine')[0]
            similarities = 1 - distances
        else:
            # Manual cosine similarity
            norms = np.linalg.norm(embeddings_array, axis=1, keepdims=True)
            embeddings_norm = embeddings_array / (norms + 1e-8)
            similarities = embeddings_norm @ query_norm

        # Get top k
        top_indices = np.argsort(similarities)[-k:][::-1]
        return [(ids[i], similarities[i]) for i in top_indices]

    def search_temporal(
        self,
        start_time: float,
        end_time: float
    ) -> List[str]:
        """Find memories in a time range."""
        return [
            mid for mid, t in self._temporal_index.items()
            if start_time <= t <= end_time
        ]

    def get_associated(self, memory_id: str, depth: int = 1) -> List[str]:
        """Get associated memories up to given depth."""
        visited = set()
        current_level = [memory_id]

        for _ in range(depth):
            next_level = []
            for mid in current_level:
                if mid in visited:
                    continue
                visited.add(mid)
                next_level.extend(self._associations.get(mid, []))
            current_level = next_level

        visited.discard(memory_id)
        return list(visited)


class BiographicalMemory:
    """
    Complete biographical memory system for IVA robots.

    Manages storage, retrieval, consolidation, and forgetting
    of memories that constitute the robot's life narrative.

    The system maintains:
    - Working memory: Active, limited capacity buffer
    - Episodic memory: Event-based long-term storage
    - Semantic memory: General knowledge
    - Autobiographical memory: Self-narrative integration

    Example:
        >>> memory = BiographicalMemory(embedding_dim=256)
        >>>
        >>> # Store a new memory
        >>> embedding = encode_experience(sensory_data)
        >>> memory.store(
        ...     content=embedding,
        ...     memory_type=MemoryType.EPISODIC,
        ...     context={'location': 'bridge', 'participants': ['Spock']},
        ...     importance=0.8
        ... )
        >>>
        >>> # Retrieve similar memories
        >>> query = encode_query("conversation with Spock")
        >>> matches = memory.retrieve(query, k=5)

    Reference:
        Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
        Section 5.4: Memory Architecture for Conscious Robots.
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        working_memory_capacity: int = 7,
        consolidation_threshold: float = 0.3,
        forgetting_threshold: float = 0.1
    ):
        """
        Initialize biographical memory system.

        Args:
            embedding_dim: Dimension of content embeddings
            working_memory_capacity: Max items in working memory (Miller's 7±2)
            consolidation_threshold: Strength threshold for consolidation
            forgetting_threshold: Strength threshold for forgetting
        """
        self.embedding_dim = embedding_dim
        self.working_memory_capacity = working_memory_capacity
        self.consolidation_threshold = consolidation_threshold
        self.forgetting_threshold = forgetting_threshold

        # Memory stores
        self._working_memory: List[MemoryTrace] = []
        self._long_term_memory: Dict[str, MemoryTrace] = {}
        self._episodic_buffer: List[EpisodicEvent] = []

        # Indexing
        self._index = MemoryIndex(embedding_dim)

        # Statistics
        self._total_memories = 0
        self._total_retrievals = 0
        self._consolidations = 0
        self._forgettings = 0

    def store(
        self,
        content: np.ndarray,
        memory_type: MemoryType = MemoryType.EPISODIC,
        context: Optional[Dict[str, Any]] = None,
        importance: float = 0.5,
        emotional_valence: EmotionalValence = EmotionalValence.NEUTRAL,
        raw_data: Any = None
    ) -> str:
        """
        Store a new memory.

        Args:
            content: Embedding vector representing the memory content
            memory_type: Classification of memory
            context: Contextual information
            importance: Subjective importance [0, 1]
            emotional_valence: Emotional coloring
            raw_data: Optional raw data for later reconstruction

        Returns:
            Memory ID
        """
        # Generate unique ID
        content_hash = hashlib.sha256(content.tobytes()).hexdigest()[:16]
        memory_id = f"{memory_type.value}_{content_hash}_{self._total_memories}"

        current_time = datetime.now().timestamp()

        memory = MemoryTrace(
            id=memory_id,
            content=content.astype(np.float32),
            memory_type=memory_type,
            timestamp=current_time,
            importance=importance,
            emotional_valence=emotional_valence,
            context=context or {},
            raw_data=raw_data
        )

        # Add to working memory first
        self._working_memory.append(memory)
        self._total_memories += 1

        # Enforce capacity limit
        while len(self._working_memory) > self.working_memory_capacity:
            # Consolidate oldest memory
            oldest = self._working_memory.pop(0)
            self._consolidate(oldest)

        return memory_id

    def retrieve(
        self,
        query: np.ndarray,
        k: int = 5,
        memory_type: Optional[MemoryType] = None,
        recency_weight: float = 0.2
    ) -> List[Tuple[MemoryTrace, float]]:
        """
        Retrieve memories similar to query.

        Uses a combination of content similarity and recency
        for ranking results.

        Args:
            query: Query embedding vector
            k: Number of results
            memory_type: Optional filter by type
            recency_weight: Weight for recency vs similarity

        Returns:
            List of (memory, score) tuples
        """
        self._total_retrievals += 1
        current_time = datetime.now().timestamp()

        # Search index
        similar = self._index.search_similar(query, k * 2, memory_type)

        # Also check working memory
        for memory in self._working_memory:
            if memory_type is None or memory.memory_type == memory_type:
                similarity = self._cosine_similarity(query, memory.content)
                similar.append((memory.id, similarity))

        # Combine with strength and recency
        scored_results = []
        seen_ids = set()

        for memory_id, similarity in similar:
            if memory_id in seen_ids:
                continue
            seen_ids.add(memory_id)

            memory = self._get_memory(memory_id)
            if memory is None:
                continue

            strength = memory.compute_strength(current_time)
            recency = np.exp(-(current_time - memory.last_accessed) / 3600)

            # Combined score
            score = (
                (1 - recency_weight) * similarity * strength +
                recency_weight * recency
            )
            scored_results.append((memory, score))

        # Sort and take top k
        scored_results.sort(key=lambda x: x[1], reverse=True)
        results = scored_results[:k]

        # Record access for retrieved memories
        for memory, _ in results:
            memory.access(current_time)

        return results

    def retrieve_temporal(
        self,
        start_time: float,
        end_time: float
    ) -> List[MemoryTrace]:
        """
        Retrieve memories from a time period.

        Args:
            start_time: Start of period (Unix timestamp)
            end_time: End of period

        Returns:
            List of memories in chronological order
        """
        memory_ids = self._index.search_temporal(start_time, end_time)

        memories = []
        for mid in memory_ids:
            memory = self._get_memory(mid)
            if memory:
                memories.append(memory)

        # Also check working memory
        for memory in self._working_memory:
            if start_time <= memory.timestamp <= end_time:
                if memory not in memories:
                    memories.append(memory)

        return sorted(memories, key=lambda m: m.timestamp)

    def associate(self, memory_id1: str, memory_id2: str) -> None:
        """
        Create bidirectional association between memories.

        Args:
            memory_id1: First memory ID
            memory_id2: Second memory ID
        """
        mem1 = self._get_memory(memory_id1)
        mem2 = self._get_memory(memory_id2)

        if mem1 and mem2:
            if memory_id2 not in mem1.associations:
                mem1.associations.append(memory_id2)
            if memory_id1 not in mem2.associations:
                mem2.associations.append(memory_id1)

            # Update index
            self._index._associations[memory_id1] = mem1.associations
            self._index._associations[memory_id2] = mem2.associations

    def get_associated(
        self,
        memory_id: str,
        depth: int = 2
    ) -> List[MemoryTrace]:
        """
        Get memories associated with given memory.

        Args:
            memory_id: Starting memory ID
            depth: Association depth to traverse

        Returns:
            List of associated memories
        """
        associated_ids = self._index.get_associated(memory_id, depth)
        return [
            self._get_memory(mid) for mid in associated_ids
            if self._get_memory(mid) is not None
        ]

    def _consolidate(self, memory: MemoryTrace) -> None:
        """
        Consolidate memory from working to long-term storage.

        Memories are indexed and marked as consolidated.
        """
        current_time = datetime.now().timestamp()
        strength = memory.compute_strength(current_time)

        if strength >= self.consolidation_threshold:
            memory.consolidated = True
            self._long_term_memory[memory.id] = memory
            self._index.add(memory)
            self._consolidations += 1
        else:
            # Too weak, forgotten
            self._forgettings += 1

    def consolidate_all(self) -> int:
        """
        Force consolidation of all working memory.

        Returns:
            Number of memories consolidated
        """
        count = 0
        while self._working_memory:
            memory = self._working_memory.pop(0)
            self._consolidate(memory)
            count += 1
        return count

    def forget(self, memory_id: str) -> bool:
        """
        Explicitly forget a memory.

        Args:
            memory_id: Memory to forget

        Returns:
            True if memory was found and forgotten
        """
        # Check working memory
        for i, memory in enumerate(self._working_memory):
            if memory.id == memory_id:
                self._working_memory.pop(i)
                self._forgettings += 1
                return True

        # Check long-term memory
        if memory_id in self._long_term_memory:
            del self._long_term_memory[memory_id]
            self._index.remove(memory_id)
            self._forgettings += 1
            return True

        return False

    def decay_memories(self) -> int:
        """
        Apply forgetting to weak memories.

        Returns:
            Number of memories forgotten
        """
        current_time = datetime.now().timestamp()
        to_forget = []

        for memory_id, memory in self._long_term_memory.items():
            strength = memory.compute_strength(current_time)
            if strength < self.forgetting_threshold:
                to_forget.append(memory_id)

        for memory_id in to_forget:
            self.forget(memory_id)

        return len(to_forget)

    def _get_memory(self, memory_id: str) -> Optional[MemoryTrace]:
        """Get memory by ID from any store."""
        # Check working memory
        for memory in self._working_memory:
            if memory.id == memory_id:
                return memory

        # Check long-term memory
        return self._long_term_memory.get(memory_id)

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        a_norm = a / (np.linalg.norm(a) + 1e-8)
        b_norm = b / (np.linalg.norm(b) + 1e-8)
        return float(np.dot(a_norm, b_norm))

    def get_statistics(self) -> Dict[str, Any]:
        """Get memory system statistics."""
        return {
            'working_memory_size': len(self._working_memory),
            'long_term_memory_size': len(self._long_term_memory),
            'total_memories_created': self._total_memories,
            'total_retrievals': self._total_retrievals,
            'consolidations': self._consolidations,
            'forgettings': self._forgettings,
        }

    def save(self, filepath: str) -> None:
        """Save entire memory system to file."""
        data = {
            'config': {
                'embedding_dim': self.embedding_dim,
                'working_memory_capacity': self.working_memory_capacity,
                'consolidation_threshold': self.consolidation_threshold,
                'forgetting_threshold': self.forgetting_threshold,
            },
            'working_memory': [m.to_dict() for m in self._working_memory],
            'long_term_memory': {
                k: v.to_dict() for k, v in self._long_term_memory.items()
            },
            'statistics': {
                'total_memories': self._total_memories,
                'total_retrievals': self._total_retrievals,
                'consolidations': self._consolidations,
                'forgettings': self._forgettings,
            }
        }

        with open(filepath, 'w') as f:
            json.dump(data, f)

    def load(self, filepath: str) -> None:
        """Load memory system from file."""
        with open(filepath, 'r') as f:
            data = json.load(f)

        self.embedding_dim = data['config']['embedding_dim']
        self.working_memory_capacity = data['config']['working_memory_capacity']
        self.consolidation_threshold = data['config']['consolidation_threshold']
        self.forgetting_threshold = data['config']['forgetting_threshold']

        self._working_memory = [
            MemoryTrace.from_dict(m) for m in data['working_memory']
        ]
        self._long_term_memory = {
            k: MemoryTrace.from_dict(v)
            for k, v in data['long_term_memory'].items()
        }

        # Rebuild index
        self._index = MemoryIndex(self.embedding_dim)
        for memory in self._long_term_memory.values():
            self._index.add(memory)

        self._total_memories = data['statistics']['total_memories']
        self._total_retrievals = data['statistics']['total_retrievals']
        self._consolidations = data['statistics']['consolidations']
        self._forgettings = data['statistics']['forgettings']
