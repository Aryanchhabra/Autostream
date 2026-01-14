"""
Intent Detection System
Classifies user messages into different intent categories
"""

import time
from enum import Enum
from typing import Dict, List
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate


class Intent(Enum):
    """User intent categories"""
    GREETING = "greeting"
    PRODUCT_INQUIRY = "product_inquiry"
    PRICING_INQUIRY = "pricing_inquiry"
    HIGH_INTENT_LEAD = "high_intent_lead"
    GENERAL_QUESTION = "general_question"


class IntentDetector:
    """Detects user intent from conversation"""
    
    def __init__(self, api_key: str = None):
        """
        Initialize intent detector
        
        Args:
            api_key: Google API key for Gemini (if None, uses environment variable)
        """
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.1,
            google_api_key=api_key
        )
        
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """You are an intent classification system for AutoStream, a SaaS video editing platform.

Classify the user's message into one of these categories:
1. greeting - Casual greetings like "hi", "hello", "hey"
2. product_inquiry - Questions about product features, capabilities, what the product does
3. pricing_inquiry - Questions about pricing, plans, costs, subscriptions
4. high_intent_lead - User shows strong interest in signing up, wants to try, mentions specific plan, ready to purchase
5. general_question - Other questions not fitting above categories

Respond with ONLY the intent category name (e.g., "greeting", "pricing_inquiry", etc.)
Do not include any explanation or additional text."""),
            ("human", "{user_message}")
        ])
    
    def detect_intent(self, user_message: str, conversation_history: List[Dict] = None) -> Intent:
        """
        Detect intent from user message
        
        Args:
            user_message: Current user message
            conversation_history: Previous conversation turns (optional)
            
        Returns:
            Detected Intent enum
        """
        # Build context from conversation history if available
        context = ""
        if conversation_history:
            recent_turns = conversation_history[-3:]  # Last 3 turns for context
            context = "\n".join([
                f"User: {turn.get('user', '')}\nAgent: {turn.get('agent', '')}"
                for turn in recent_turns
            ])
        
        full_message = f"{context}\n\nCurrent message: {user_message}" if context else user_message
        
        chain = self.prompt_template | self.llm
        response = self._invoke_with_retry(chain, {"user_message": full_message})
        
        intent_str = response.content.strip().lower()
        
        # Map response to Intent enum
        intent_mapping = {
            "greeting": Intent.GREETING,
            "product_inquiry": Intent.PRODUCT_INQUIRY,
            "pricing_inquiry": Intent.PRICING_INQUIRY,
            "high_intent_lead": Intent.HIGH_INTENT_LEAD,
            "general_question": Intent.GENERAL_QUESTION
        }
        
        return intent_mapping.get(intent_str, Intent.GENERAL_QUESTION)
    
    def _invoke_with_retry(self, chain, inputs, max_retries=3, base_delay=2):
        """Invoke chain with retry logic for rate limiting"""
        for attempt in range(max_retries):
            try:
                return chain.invoke(inputs)
            except Exception as e:
                error_str = str(e).lower()
                # Check if it's a rate limit error
                if "429" in error_str or "resource_exhausted" in error_str or "quota" in error_str:
                    if attempt < max_retries - 1:
                        # Calculate exponential backoff delay
                        delay = base_delay * (2 ** attempt)
                        time.sleep(delay)
                        continue
                    else:
                        # Return default intent on final failure
                        return type('obj', (object,), {'content': 'general_question'})()
                else:
                    # Not a rate limit error, raise immediately
                    raise
        return chain.invoke(inputs)
    
    def is_high_intent(self, user_message: str, conversation_history: List[Dict] = None) -> bool:
        """
        Check if user shows high intent to sign up
        
        Args:
            user_message: Current user message
            conversation_history: Previous conversation turns
            
        Returns:
            True if high intent detected
        """
        intent = self.detect_intent(user_message, conversation_history)
        return intent == Intent.HIGH_INTENT_LEAD

