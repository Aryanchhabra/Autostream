# AutoStream Conversational AI Agent

A conversational AI agent for AutoStream, an automated video editing platform for content creators. This agent handles customer inquiries, answers questions about pricing and features, and captures leads when users are ready to sign up.

## Features

- Intent Detection: Classifies user messages into greetings, product inquiries, pricing questions, or high-intent leads
- RAG-Powered Knowledge Retrieval: Answers questions using a local knowledge base with semantic search
- Intelligent Lead Capture: Collects user information (name, email, platform) only when high intent is detected
- State Management: Maintains conversation context across multiple turns using LangGraph
- Tool Execution: Calls lead capture API only after collecting all required information

## Prerequisites

- Python 3.9 or higher
- Google API Key for Gemini 2.5 Flash (get one from [Google AI Studio](https://makersuite.google.com/app/apikey))

## Installation

1. Clone the repository
   ```bash
   git clone <repository-url>
   cd Service
   ```

2. Create a virtual environment (recommended)
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

4. Set up your API key
   
   Option 1: Environment variable (recommended)
   ```bash
   # On Windows (PowerShell)
   $env:GOOGLE_API_KEY="your-api-key-here"
   
   # On macOS/Linux
   export GOOGLE_API_KEY="your-api-key-here"
   ```
   
   Option 2: Create a .env file
   ```bash
   # Create .env file with your API key
   echo GOOGLE_API_KEY=your-api-key-here > .env
   ```
   
   The agent will automatically load the API key from the .env file if python-dotenv is installed.

5. Verify setup (optional)
   ```bash
   python setup.py
   ```

## Usage

### Running the Agent

Start the interactive agent:
```bash
python main.py
```

The agent will prompt you for your Google API key if it's not set in the environment. Then you can start chatting.

### Testing the Agent

To test all required capabilities, try this conversation flow:

Step 1: Pricing Inquiry
```
You: Hi, tell me about your pricing.
```
The agent should retrieve and display pricing information from the knowledge base.

Step 2: High-Intent Detection
```
You: That sounds good, I want to try the Pro plan for my YouTube channel.
```
The agent should detect high intent and start collecting lead information.

Step 3: Lead Collection
The agent will ask for information one at a time:
- First: "What's your name?" → Provide your name
- Second: "What's your email?" → Provide your email
- Third: "Which platform?" → Provide platform (YouTube, Instagram, etc.)

Step 4: Lead Capture
Once all three pieces of information are collected, the agent will automatically call the `mock_lead_capture` tool and display a success message.

### Example Conversation

```
You: Hi, tell me about your pricing.

Agent: Hello! I'd be happy to tell you about AutoStream's pricing plans.

We offer two plans:

Basic Plan - $29/month
- 10 videos per month
- 720p resolution
- Basic editing tools

Pro Plan - $79/month
- Unlimited videos
- 4K resolution
- AI captions
- Advanced editing tools

Is there a specific plan you're interested in?

You: That sounds good, I want to try the Pro plan for my YouTube channel.

Agent: That's great! The Pro plan is perfect for YouTube creators with unlimited videos and 4K resolution.

To get you started, I'll need a few details. What's your full name?

You: John Doe

Agent: Thanks, John! What's your email address?

You: john.doe@example.com

Agent: Perfect! And which platform do you primarily create content for? (e.g., YouTube, Instagram, TikTok)

You: YouTube

============================================================
Lead captured successfully!
   Name: John Doe
   Email: john.doe@example.com
   Platform: YouTube
============================================================

Agent: Excellent! I've captured your information. Our team will reach out shortly to help you get started with the Pro plan!
```

## Architecture

### Why LangGraph?

I chose LangGraph over AutoGen for this project for a few reasons:

1. Explicit State Management: LangGraph provides a clear, typed state schema that makes conversation state management transparent and debuggable. The `AgentState` TypedDict explicitly defines what information is maintained across turns.

2. Workflow Control: LangGraph's graph-based architecture allows for precise control over the conversation flow. The conditional edges (`should_use_tools`) enable intelligent routing between agent reasoning and tool execution.

3. Memory Integration: LangGraph's built-in checkpointing system (MemorySaver) provides persistent memory across conversation sessions, which is essential for maintaining context in real-world deployments.

4. Tool Orchestration: The ToolNode abstraction makes it easy to integrate tools (like lead capture) while maintaining clean separation between agent logic and tool execution.

5. Production Ready: LangGraph is designed with production deployments in mind, offering better observability and easier integration with monitoring systems.

### State Management

The agent uses LangGraph's state management system with the following components:

- AgentState TypedDict: Defines the state schema including messages, conversation history, detected intent, collected lead information, and lead capture status.

- MemorySaver: Provides persistent checkpointing, allowing the agent to maintain context across multiple conversation turns (up to 6 turns as required).

- Thread-based Sessions: Each conversation uses a thread_id, enabling multiple concurrent conversations with isolated state.

- State Updates: After each turn, the state is updated with:
  - New messages (user input + agent response)
  - Conversation history (last 6 turns)
  - Detected intent
  - Collected information (name, email, platform)
  - Lead capture status

This approach ensures the agent can remember previous context, track what information has been collected, avoid asking for the same information twice, and make informed decisions based on conversation history.

### Component Breakdown

1. RAG Pipeline (`rag_pipeline.py`): 
   - Loads knowledge base from JSON
   - Creates vector embeddings using Gemini embeddings
   - Uses FAISS for efficient similarity search
   - Retrieves relevant context for user queries

2. Intent Detector (`intent_detector.py`):
   - Uses Gemini 2.5 Flash for fast intent classification
   - Considers conversation history for context-aware detection
   - Returns structured Intent enum values

3. Agent (`agent.py`):
   - Main LangGraph workflow
   - Integrates RAG, intent detection, and tool execution
   - Manages conversation state and flow

4. Tools (`tools.py`):
   - Defines the lead capture tool
   - Validates required parameters before execution

## WhatsApp Integration via Webhooks

To integrate this agent with WhatsApp, you would follow these steps:

### Architecture Overview

1. Webhook Setup: Configure a webhook endpoint that receives incoming WhatsApp messages from the WhatsApp Business API (or Twilio, MessageBird, etc.)

2. Message Processing Flow:
   ```
   WhatsApp Message → Webhook Endpoint → Agent Processing → Response → WhatsApp API → User
   ```

3. Implementation Steps:

   a. Webhook Endpoint (using Flask/FastAPI):
   ```python
   @app.route('/webhook', methods=['POST'])
   def webhook():
       data = request.json
       user_message = data['message']
       phone_number = data['from']
       
       # Use phone_number as thread_id for state management
       response = agent.chat(user_message, thread_id=phone_number)
       
       # Send response back via WhatsApp API
       send_whatsapp_message(phone_number, response)
   ```

   b. State Management: Use the phone number as the `thread_id` to maintain separate conversation states for each user.

   c. Async Processing: For production, use async processing (Celery, Redis Queue) to handle multiple concurrent conversations without blocking.

   d. Error Handling: Implement retry logic and fallback responses for API failures.

   e. Security: 
   - Verify webhook signatures from WhatsApp
   - Rate limiting to prevent abuse
   - Input sanitization

4. WhatsApp Business API Setup:
   - Register with Meta's WhatsApp Business API
   - Configure webhook URL in Meta Business Manager
   - Handle verification challenge (GET request with hub.verify_token)

5. Deployment Considerations:
   - Use HTTPS for webhook endpoint (required by WhatsApp)
   - Deploy on scalable infrastructure (AWS Lambda, Google Cloud Functions, or containerized service)
   - Set up monitoring and logging for conversation tracking
   - Implement message queuing for high-volume scenarios

This architecture allows the agent to handle WhatsApp conversations while maintaining the same core capabilities (intent detection, RAG, lead capture) through the webhook interface.

## Project Structure

```
Service/
├── main.py                 # CLI interface and entry point
├── agent.py               # Main LangGraph agent implementation
├── rag_pipeline.py        # RAG pipeline for knowledge retrieval
├── intent_detector.py     # Intent detection system
├── tools.py               # Tool definitions (lead capture)
├── setup.py               # Setup verification script
├── knowledge_base.json    # Company knowledge base (pricing, policies)
├── requirements.txt       # Python dependencies
├── .gitignore            # Git ignore rules
└── README.md             # This file
```

## Testing

The agent can be tested interactively through the CLI. For automated testing, you can create test scripts that call the `agent.chat()` method with various inputs.

Example test cases:
- Pricing inquiries
- Product feature questions
- High-intent lead scenarios
- Multi-turn conversations

## Notes

- The agent uses Gemini 2.5 Flash for fast, cost-effective responses
- Knowledge base is stored locally in JSON format for easy updates
- Vector embeddings are generated on-the-fly (consider caching for production)
- Memory is stored in-memory (use persistent storage for production deployments)
