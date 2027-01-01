import os
import random

from locust import HttpUser, task, between

SAMPLE_QUERIES = [
    "What is recursion in computer science?",
    "Explain the difference between REST and GraphQL.",
    "How does machine learning improve RAG systems?",
    "What are the benefits of microservices architecture?",
    "Describe the role of embeddings in vector databases.",
    "Why is caching important in distributed systems?",
    "What is the purpose of a message queue?",
    "How does load balancing work in cloud computing?",
    "Explain the CAP theorem.",
    "What is the difference between SQL and NoSQL databases?"
]

# Needed when the gateway has API_KEYS set. Raise or remove RATE_LIMIT_PER_MINUTE for
# load tests: every simulated user shares this key, so they share its limit.
API_KEY = os.getenv("API_KEY", "")
HEADERS = {"Content-Type": "application/json"}
if API_KEY:
    HEADERS["Authorization"] = f"Bearer {API_KEY}"


class ChatbotUser(HttpUser):
    wait_time = between(1, 3)  # Wait 1-3 seconds between requests

    @task
    def send_rag_query(self):
        """Send a query to the API gateway."""
        query = random.choice(SAMPLE_QUERIES)
        self.client.post(
            "/query",
            json={"query": query},
            headers=HEADERS,
            name="/query"
        )
