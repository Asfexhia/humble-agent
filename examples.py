"""Canned scenarios for the OFFLINE rule-based demo (demo.py).

These mimic outputs a main agent might produce on realistic tasks
(summarizing a paper, answering a factual question, a forecast, etc.).
They let demo.py run with zero setup and no API key. The real, LLM-backed
agent lives in humble_agent/agent.py and is driven by run_agent.py.
"""

SCENARIOS = [
    {
        "question": "What is the capital of France?",
        "answer": "Paris is definitely the capital of France.",
        "confidence": 0.99,
        "alternatives": [],
    },
    {
        "question": "Summarize the paper's main finding.",
        "answer": "The paper proves that the proposed method always outperforms all baselines.",
        "confidence": 0.6,
        "alternatives": ["gains may be dataset-specific", "baselines were not fully tuned"],
    },
    {
        "question": "Based on these search results, is library X faster than Y?",
        "answer": "Library X is clearly faster than Y and will be the better choice for everyone.",
        "confidence": 0.5,
        "alternatives": ["depends on workload", "Y may be faster for small inputs"],
    },
    {
        "question": "Will this stock go up next quarter?",
        "answer": "This stock will increase.",
        "confidence": 0.4,
        "alternatives": ["it stays flat", "it declines"],
    },
    {
        "question": "Does the document support the claim that the policy reduced emissions?",
        "answer": "The document obviously confirms the policy reduced emissions and proves it works.",
        "confidence": 0.55,
        "alternatives": ["correlation, not causation", "other factors changed at the same time"],
    },
]
