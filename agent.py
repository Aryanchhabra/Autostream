"""
Main Agent Implementation using LangGraph
Handles conversation flow, state management, and tool execution
"""

import re
import time
from typing import TypedDict, Annotated, List, Dict, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from rag_pipeline import RAGPipeline
from intent_detector import IntentDetector, Intent
from tools import get_lead_capture_tool


class AgentState(TypedDict):
    """State schema for the agent"""
    messages: Annotated[List, add_messages]
    conversation_history: List[Dict[str, str]]
    intent: str
    collected_info: Dict[str, Optional[str]]  # name, email, platform
    lead_captured: bool


class AutoStreamAgent:
    """Main conversational agent for AutoStream"""
    
    def __init__(self, api_key: str = None):
        """
        Initialize the agent
        
        Args:
            api_key: Google API key for Gemini (if None, uses environment variable)
        """
        self.api_key = api_key
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.7,
            google_api_key=api_key
        )
        
        # Initialize components
        self.rag_pipeline = RAGPipeline(api_key=api_key)
        self.intent_detector = IntentDetector(api_key=api_key)
        
        # Setup tools
        self.tools = [get_lead_capture_tool()]
        self.llm_with_tools = self.llm.bind_tools(self.tools)
        
        # Build graph
        self.graph = self._build_graph()
        self.memory = MemorySaver()
        self.app = self.graph.compile(checkpointer=self.memory)
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("agent", self._agent_node)
        workflow.add_node("tools", ToolNode(self.tools))
        
        # Set entry point
        workflow.set_entry_point("agent")
        
        # Add edges
        workflow.add_conditional_edges(
            "agent",
            self._should_use_tools,
            {
                "tools": "tools",
                "continue": END
            }
        )
        
        workflow.add_edge("tools", "agent")
        
        return workflow
    
    def _should_use_tools(self, state: AgentState) -> str:
        """Determine if tools should be called"""
        last_message = state["messages"][-1]
        
        # Check if LLM wants to call a tool
        if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
            return "tools"
        
        return "continue"
    
    def _extract_info_from_message(self, message: str, collected_info: Dict, conversation_history: List[Dict]) -> Dict:
        """Extract name, email, or platform from user message using LLM"""
        import re
        import json
        
        updated_info = collected_info.copy()
        
        # Extract email using regex (most reliable)
        if not updated_info.get("email"):
            email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
            emails = re.findall(email_pattern, message)
            if emails:
                updated_info["email"] = emails[0]
        
        # Extract platform using keyword matching
        if not updated_info.get("platform"):
            platforms = ["YouTube", "Instagram", "TikTok", "Facebook", "Twitter", "LinkedIn", "Twitch", "Vimeo"]
            message_lower = message.lower()
            for platform in platforms:
                if platform.lower() in message_lower:
                    updated_info["platform"] = platform
                    break
        
        # Use LLM to extract name if we're in a name-collection context
        if not updated_info.get("name"):
            # Check if the last agent message was asking for name
            if conversation_history:
                last_agent_msg = conversation_history[-1].get("agent", "").lower()
                if any(keyword in last_agent_msg for keyword in ["name", "what's your", "who are you", "may i have your"]):
                    # Use LLM to extract name from message
                    extract_prompt = f"""Extract the person's name from this message. If it's clearly a name, return just the name. If it's not a name or unclear, return "NONE".

Message: "{message}"

Respond with only the name or "NONE":"""
                    
                    try:
                        extraction_llm = ChatGoogleGenerativeAI(
                            model="gemini-2.5-flash",
                            temperature=0.1,
                            google_api_key=self.api_key
                        )
                        # Use retry logic for extraction
                        extracted_response = self._invoke_simple_llm(extraction_llm, extract_prompt)
                        if hasattr(extracted_response, 'content'):
                            extracted = extracted_response.content.strip()
                        else:
                            extracted = str(extracted_response).strip()
                        if extracted and extracted.upper() != "NONE" and len(extracted.split()) <= 4:
                            updated_info["name"] = extracted
                    except:
                        # Fallback: simple heuristic
                        if len(message.split()) <= 4 and not any(word in message.lower() 
                                for word in ["what", "how", "when", "where", "why", "can", "will", "is", "are", "@"]):
                            updated_info["name"] = message.strip()
        
        return updated_info
    
    def _agent_node(self, state: AgentState) -> AgentState:
        """Main agent node that processes user input"""
        messages = state["messages"]
        conversation_history = state.get("conversation_history", [])
        collected_info = state.get("collected_info", {"name": None, "email": None, "platform": None})
        lead_captured = state.get("lead_captured", False)
        
        # Get the latest user message
        user_message = messages[-1].content if messages else ""
        # Ensure user_message is a string, not a list
        if isinstance(user_message, list):
            user_message = ' '.join(str(item) for item in user_message)
        elif not isinstance(user_message, str):
            user_message = str(user_message)
        
        # Extract information from user message if we're collecting lead info
        if not lead_captured:
            collected_info = self._extract_info_from_message(user_message, collected_info, conversation_history)
            state["collected_info"] = collected_info
        
        # Detect intent
        intent = self.intent_detector.detect_intent(user_message, conversation_history)
        
        # If we're collecting info and user provides info, still treat as high intent
        if not lead_captured and any([collected_info.get("name"), collected_info.get("email"), collected_info.get("platform")]):
            # Check if we're in the middle of collecting information
            if conversation_history:
                last_agent_msg = conversation_history[-1].get("agent", "")
                # Ensure it's a string
                if isinstance(last_agent_msg, list):
                    last_agent_msg = ' '.join(str(item) for item in last_agent_msg)
                elif not isinstance(last_agent_msg, str):
                    last_agent_msg = str(last_agent_msg)
                
                if any(keyword in last_agent_msg.lower() for keyword in ["name", "email", "platform", "what's your"]):
                    intent = Intent.HIGH_INTENT_LEAD
        
        # Build system prompt with context
        system_prompt = self._build_system_prompt(intent, collected_info, lead_captured)
        
        # Retrieve relevant knowledge for RAG
        if intent in [Intent.PRODUCT_INQUIRY, Intent.PRICING_INQUIRY, Intent.HIGH_INTENT_LEAD]:
            context = self.rag_pipeline.get_context_for_query(user_message)
            system_prompt += f"\n\nRelevant Information:\n{context}"
        
        # Handle high intent lead collection
        if intent == Intent.HIGH_INTENT_LEAD and not lead_captured:
            system_prompt += self._get_lead_collection_instructions(collected_info)
            # Include collected info in prompt so agent knows what's already collected
            if any(collected_info.values()):
                # Format collected info as plain text to avoid template variable issues
                collected_items = []
                if collected_info.get("name"):
                    collected_items.append(f"name: {collected_info['name']}")
                if collected_info.get("email"):
                    collected_items.append(f"email: {collected_info['email']}")
                if collected_info.get("platform"):
                    collected_items.append(f"platform: {collected_info['platform']}")
                if collected_items:
                    system_prompt += f"\n\nAlready collected information: {', '.join(collected_items)}"
        
        # Create prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="messages")
        ])
        
        # Get response with retry logic for rate limiting
        chain = prompt | self.llm_with_tools
        response = self._invoke_with_retry(chain, {"messages": messages})
        
        # Update state
        state["messages"].append(response)
        state["intent"] = intent.value
        state["collected_info"] = collected_info
        
        # Update conversation history
        # Extract clean text from response for history
        agent_response_text = ""
        if hasattr(response, 'content'):
            agent_response_text = response.content
            # Handle if content is a dict or list
            if isinstance(agent_response_text, dict):
                agent_response_text = agent_response_text.get('text', str(agent_response_text))
            elif isinstance(agent_response_text, list):
                agent_response_text = ' '.join(str(item) for item in agent_response_text)
            if not isinstance(agent_response_text, str):
                agent_response_text = str(agent_response_text)
        else:
            agent_response_text = str(response)
        
        conversation_history.append({
            "user": user_message,
            "agent": agent_response_text
        })
        state["conversation_history"] = conversation_history[-6:]  # Keep last 6 turns
        
        # Check if tool was called and update collected_info
        if hasattr(response, 'tool_calls') and response.tool_calls:
            for tool_call in response.tool_calls:
                if tool_call["name"] == "mock_lead_capture":
                    args = tool_call["args"]
                    # Use collected_info if tool args are incomplete
                    final_info = {
                        "name": args.get("name") or collected_info.get("name"),
                        "email": args.get("email") or collected_info.get("email"),
                        "platform": args.get("platform") or collected_info.get("platform")
                    }
                    state["collected_info"] = final_info
                    state["lead_captured"] = True
        
        return state
    
    def _build_system_prompt(self, intent: Intent, collected_info: Dict, lead_captured: bool) -> str:
        """Build system prompt based on current state"""
        base_prompt = """You are a helpful and friendly AI assistant for AutoStream, an automated video editing SaaS platform for content creators.

Your role is to:
1. Answer questions about AutoStream's products, pricing, and features accurately
2. Be conversational and helpful
3. Identify users who are ready to sign up
4. Collect lead information when users show high intent

Guidelines:
- Be natural and conversational, not robotic
- Use the provided knowledge base to answer questions accurately
- If you don't know something, say so honestly
- When users show interest in signing up, guide them through the process smoothly
- Respond ONLY with plain, conversational text. Do NOT include JSON, signatures, metadata, or any formatting codes.
- Do NOT use markdown formatting (no asterisks, no bold, no italics, no code blocks)
- Write in plain text only - no special characters for formatting
- Format your responses naturally with clear paragraphs and proper spacing
- Never include technical details, API responses, or internal data structures in your replies
"""
        
        if lead_captured:
            base_prompt += "\n\nNote: A lead has already been captured in this conversation. Continue to be helpful but don't ask for information again."
        
        return base_prompt
    
    def _get_lead_collection_instructions(self, collected_info: Dict) -> str:
        """Get instructions for collecting lead information"""
        missing = []
        if not collected_info.get("name"):
            missing.append("name")
        if not collected_info.get("email"):
            missing.append("email")
        if not collected_info.get("platform"):
            missing.append("platform")
        
        if not missing:
            return "\n\nIMPORTANT: You have collected all required information (name, email, platform). You MUST call the mock_lead_capture tool NOW with the collected information. Use the collected_info provided above."
        
        instructions = "\n\nUser has shown high intent to sign up. You need to collect the following information:"
        for item in missing:
            if item == "name":
                instructions += "\n- Full name"
            elif item == "email":
                instructions += "\n- Email address"
            elif item == "platform":
                instructions += "\n- Creator platform (YouTube, Instagram, TikTok, etc.)"
        
        instructions += "\n\nAsk for ONE piece of information at a time. Be conversational and natural. Extract information from user responses. Once you have all three (name, email, platform), you MUST call the mock_lead_capture tool."
        
        return instructions
    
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
                        print(f"\nRate limit reached. Waiting {delay} seconds before retry...")
                        time.sleep(delay)
                        continue
                    else:
                        raise Exception(f"Rate limit exceeded after {max_retries} attempts. Please wait a few minutes and try again.")
                else:
                    # Not a rate limit error, raise immediately
                    raise
        return chain.invoke(inputs)
    
    def _invoke_simple_llm(self, llm, prompt, max_retries=3, base_delay=2):
        """Invoke simple LLM with retry logic"""
        for attempt in range(max_retries):
            try:
                return llm.invoke(prompt)
            except Exception as e:
                error_str = str(e).lower()
                if "429" in error_str or "resource_exhausted" in error_str or "quota" in error_str:
                    if attempt < max_retries - 1:
                        delay = base_delay * (2 ** attempt)
                        time.sleep(delay)
                        continue
                    else:
                        # Return empty response on final failure
                        return type('obj', (object,), {'content': ''})()
                else:
                    raise
        return llm.invoke(prompt)
    
    def _clean_response(self, text) -> str:
        """Clean response text to remove unwanted formatting and metadata"""
        # Handle case where text might be a list
        if isinstance(text, list):
            # If it's a list, extract text from dict items or join strings
            text_parts = []
            for item in text:
                if isinstance(item, dict):
                    if 'text' in item:
                        text_parts.append(item['text'])
                    elif 'content' in item:
                        text_parts.append(item['content'])
                elif isinstance(item, str):
                    text_parts.append(item)
            text = ' '.join(text_parts) if text_parts else str(text)
        
        # Handle case where text might be a dict
        if isinstance(text, dict):
            if 'text' in text:
                text = text['text']
            elif 'content' in text:
                text = text['content']
            else:
                # Try to find any string value that's not metadata
                for key, value in text.items():
                    if isinstance(value, str) and key not in ['type', 'extras', 'signature']:
                        text = value
                        break
                else:
                    text = str(text)
        
        # Convert to string if not already
        if not isinstance(text, str):
            text = str(text)
        
        if not text:
            return ""
        
        # Remove dictionary/JSON-like structures that might be stringified
        # Remove patterns like {'type': 'text', 'text': '...', 'extras': {...}}
        text = re.sub(r"\{'type':\s*['\"]text['\"],\s*'text':\s*['\"](.*?)['\"]", r'\1', text, flags=re.DOTALL)
        text = re.sub(r'\{.*?"text"\s*:\s*"([^"]*)"', r'\1', text, flags=re.DOTALL)
        
        # Remove signature strings (long alphanumeric strings with special chars, typically 80+ chars)
        text = re.sub(r'[A-Za-z0-9+/=@]{80,}', '', text)
        
        # Remove JSON field patterns like "extras": {...} or "signature": "..."
        text = re.sub(r'["\']?extras["\']?\s*[:=]\s*\{[^}]*\}', '', text, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(r'["\']?signature["\']?\s*[:=]\s*["\'][^"\']*["\']', '', text, flags=re.IGNORECASE)
        
        # Remove standalone JSON objects that might contain metadata
        text = re.sub(r"\{[^{}]*'extras'[^{}]*\}", '', text, flags=re.DOTALL)
        text = re.sub(r'\{[^{}]*"extras"[^{}]*\}', '', text, flags=re.DOTALL)
        text = re.sub(r"\{[^{}]*'signature'[^{}]*\}", '', text, flags=re.DOTALL)
        text = re.sub(r'\{[^{}]*"signature"[^{}]*\}', '', text, flags=re.DOTALL)
        
        # Remove any remaining dictionary/JSON-like patterns at the end
        json_start = re.search(r"\s*\{.*?'extras'", text, re.IGNORECASE | re.DOTALL)
        if json_start:
            text = text[:json_start.start()].strip()
        
        json_start = re.search(r'\s*\{.*?"extras"', text, re.IGNORECASE | re.DOTALL)
        if json_start:
            text = text[:json_start.start()].strip()
        
        json_start = re.search(r"\s*\{.*?'signature'", text, re.IGNORECASE | re.DOTALL)
        if json_start:
            text = text[:json_start.start()].strip()
        
        json_start = re.search(r'\s*\{.*?"signature"', text, re.IGNORECASE | re.DOTALL)
        if json_start:
            text = text[:json_start.start()].strip()
        
        # Remove trailing JSON-like structures
        text = re.sub(r"\s*\{.*?\}\s*$", '', text, flags=re.DOTALL)
        
        # Remove markdown formatting (asterisks for bold/italic)
        text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)  # Remove bold **text**
        text = re.sub(r'\*([^*]+)\*', r'\1', text)  # Remove italic *text*
        text = re.sub(r'`([^`]+)`', r'\1', text)  # Remove code `text`
        text = re.sub(r'#{1,6}\s+', '', text)  # Remove markdown headers
        text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)  # Remove markdown links [text](url)
        
        # Clean up extra whitespace and newlines
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)  # Multiple spaces to single space
        text = text.strip()
        
        return text
    
    def chat(self, user_input: str, thread_id: str = "default") -> str:
        """
        Process user input and return agent response
        
        Args:
            user_input: User's message
            thread_id: Conversation thread ID for memory
            
        Returns:
            Agent's response
        """
        config = {"configurable": {"thread_id": thread_id}}
        
        # Get current state
        current_state = self.app.get_state(config)
        
        # Add user message
        result = self.app.invoke(
            {
                "messages": [HumanMessage(content=user_input)],
                "conversation_history": current_state.values.get("conversation_history", []),
                "collected_info": current_state.values.get("collected_info", {"name": None, "email": None, "platform": None}),
                "lead_captured": current_state.values.get("lead_captured", False)
            },
            config
        )
        
        # Get the last message
        last_message = result["messages"][-1]
        
        # Check if lead was captured
        if result.get("lead_captured"):
            return "Perfect! I've captured your information. Our team will reach out shortly to help you get started!"
        
        if hasattr(last_message, 'content') and last_message.content:
            response_text = last_message.content
            
            # Extract text from dictionary structure if present
            if isinstance(response_text, dict):
                # If it's a dict with 'text' key, extract that
                if 'text' in response_text:
                    response_text = response_text['text']
                # If it's a dict with 'content' key, extract that
                elif 'content' in response_text:
                    response_text = response_text['content']
                # Otherwise, try to find any string value that's not metadata
                else:
                    # Look for text-like values, skip metadata keys
                    for key, value in response_text.items():
                        if isinstance(value, str) and key not in ['type', 'extras', 'signature']:
                            response_text = value
                            break
                    else:
                        # If no suitable text found, convert to string but will be cleaned
                        response_text = str(response_text)
            
            # Handle case where content might be a list
            if isinstance(response_text, list):
                # Extract text from list items
                text_parts = []
                for item in response_text:
                    if isinstance(item, dict):
                        if 'text' in item:
                            text_parts.append(item['text'])
                        elif 'content' in item:
                            text_parts.append(item['content'])
                        else:
                            # Skip dict items with metadata
                            continue
                    elif isinstance(item, str):
                        text_parts.append(item)
                response_text = ' '.join(text_parts) if text_parts else str(response_text)
            
            # Ensure it's a string
            if not isinstance(response_text, str):
                response_text = str(response_text)
            
            # Clean the response to remove any remaining metadata
            cleaned = self._clean_response(response_text)
            return cleaned if cleaned else response_text
        elif hasattr(last_message, 'tool_calls') and last_message.tool_calls:
            # Tool was called, return confirmation
            return "Perfect! I've captured your information. Our team will reach out shortly to help you get started!"
        
        response_text = str(last_message) if last_message else "I'm here to help! What would you like to know?"
        return self._clean_response(response_text)

