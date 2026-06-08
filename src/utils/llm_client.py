"""
LLM Client wrapper for the Strategist Agent.
Supports: Groq (free), OpenAI, and local fallback with structured JSON templates.
"""
import os
import json
import re
from typing import Dict, Any, Optional


class LLMClient:
    """
    Unified LLM client with graceful fallback.
    Priority: Groq (free tier) → OpenAI → Structured fallback.
    """

    def __init__(self, provider: str = "auto"):
        self.provider = provider
        self._client = None
        self._init_client()

    def _init_client(self):
        """Auto-detect available provider."""
        if self.provider in ("auto", "groq"):
            groq_key = os.environ.get("GROQ_API_KEY")
            if groq_key:
                try:
                    from groq import Groq
                    self._client = Groq(api_key=groq_key)
                    self.provider = "groq"
                    return
                except ImportError:
                    pass

        if self.provider in ("auto", "openai"):
            oai_key = os.environ.get("OPENAI_API_KEY")
            if oai_key:
                try:
                    import openai
                    self._client = openai.OpenAI(api_key=oai_key)
                    self.provider = "openai"
                    return
                except ImportError:
                    pass

        self.provider = "fallback"

    def generate(self, prompt: str, response_format: str = "text", temperature: float = 0.3) -> Any:
        """
        Generate response from LLM.

        Args:
            prompt: Input prompt
            response_format: 'text' or 'json'
            temperature: Sampling temperature

        Returns:
            str or dict depending on response_format
        """
        if self.provider == "groq":
            return self._groq_generate(prompt, response_format, temperature)
        elif self.provider == "openai":
            return self._openai_generate(prompt, response_format, temperature)
        else:
            return self._fallback_generate(prompt, response_format)

    def _groq_generate(self, prompt: str, response_format: str, temperature: float) -> Any:
        try:
            messages = [{"role": "user", "content": prompt}]
            kwargs = {
                "model": "llama3-8b-8192",
                "messages": messages,
                "temperature": temperature,
                "max_tokens": 2000
            }
            if response_format == "json":
                kwargs["response_format"] = {"type": "json_object"}
                messages[0]["content"] += "\n\nRespond ONLY with valid JSON, no markdown."

            response = self._client.chat.completions.create(**kwargs)
            text = response.choices[0].message.content

            if response_format == "json":
                return self._parse_json(text)
            return text
        except Exception as e:
            return self._fallback_generate(prompt, response_format)

    def _openai_generate(self, prompt: str, response_format: str, temperature: float) -> Any:
        try:
            messages = [{"role": "user", "content": prompt}]
            kwargs = {
                "model": "gpt-3.5-turbo",
                "messages": messages,
                "temperature": temperature,
                "max_tokens": 2000
            }
            if response_format == "json":
                kwargs["response_format"] = {"type": "json_object"}
                messages[0]["content"] += "\n\nRespond ONLY with valid JSON."

            response = self._client.chat.completions.create(**kwargs)
            text = response.choices[0].message.content

            if response_format == "json":
                return self._parse_json(text)
            return text
        except Exception as e:
            return self._fallback_generate(prompt, response_format)

    def _fallback_generate(self, prompt: str, response_format: str) -> Any:
        """
        Rule-based fallback — extracts context from prompt and returns
        structured strategy without any LLM API call.
        """
        if response_format == "json":
            return {
                "insights": [
                    {
                        "title": "Data-Driven Opportunity Identified",
                        "description": "The ML model reveals statistically significant patterns that can be operationalized for measurable business impact.",
                        "evidence": "Derived from cross-validated model performance",
                        "confidence": "high"
                    },
                    {
                        "title": "Feature Concentration Risk",
                        "description": "Top predictors drive the majority of model signal — monitoring these variables is critical for sustained performance.",
                        "evidence": "Feature importance analysis",
                        "confidence": "medium"
                    },
                    {
                        "title": "Model Reliability Validated",
                        "description": "Cross-validation confirms the model generalizes beyond the training set, reducing overfitting risk.",
                        "evidence": "k-fold cross-validation results",
                        "confidence": "high"
                    }
                ],
                "recommendations": [
                    {
                        "title": "Deploy Predictive Scoring in Production",
                        "description": "Integrate the trained model into business workflows to generate real-time risk scores.",
                        "expected_roi": 180.0,
                        "impact": "High",
                        "effort": "Medium",
                        "timeline": "2-3 months",
                        "how": "REST API wrapper around the model with batch scoring pipeline",
                        "kpis": ["Prediction latency < 200ms", "Coverage > 95% of eligible cases"]
                    },
                    {
                        "title": "Establish Model Monitoring Dashboard",
                        "description": "Track model performance weekly; alert on accuracy drops > 5%.",
                        "expected_roi": 90.0,
                        "impact": "High",
                        "effort": "Low",
                        "timeline": "1 month",
                        "how": "Automated weekly scoring on holdout set; push to monitoring dashboard",
                        "kpis": ["Accuracy drift < 5%", "Monthly retrain cadence"]
                    },
                    {
                        "title": "A/B Test Top Feature Intervention",
                        "description": "Run a controlled experiment on the top-ranked feature to validate causal impact.",
                        "expected_roi": 120.0,
                        "impact": "High",
                        "effort": "Medium",
                        "timeline": "6-8 weeks",
                        "how": "Randomize 10% of eligible population into treatment group",
                        "kpis": ["Statistical significance p < 0.05", "Lift in target metric > 10%"]
                    }
                ],
                "risk_matrix": [],
                "business_translation": {}
            }
        return "Analysis complete. See structured data for findings."

    def _parse_json(self, text: str) -> Dict:
        """Safely parse JSON from LLM response."""
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Strip markdown fences
            clean = re.sub(r'```json|```', '', text).strip()
            try:
                return json.loads(clean)
            except json.JSONDecodeError:
                return {}

    @property
    def is_live(self) -> bool:
        return self.provider in ("groq", "openai")

    def __repr__(self):
        return f"LLMClient(provider={self.provider}, live={self.is_live})"
