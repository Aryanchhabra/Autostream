"""
Main entry point for the AutoStream Conversational AI Agent
Provides a CLI interface for testing and demonstration
"""

import os
import sys

# Load environment variables from .env file if it exists
try:
    from dotenv import load_dotenv
    try:
        load_dotenv(encoding='utf-8')
    except UnicodeDecodeError:
        # Try to fix encoding issues
        try:
            load_dotenv(encoding='utf-16')
        except:
            pass  # Skip .env if encoding issues persist
except ImportError:
    pass  # python-dotenv is optional
except Exception:
    pass  # Skip .env loading if any error occurs

from agent import AutoStreamAgent


def print_welcome():
    """Print welcome message"""
    print("\n" + "="*70)
    print(" " * 15 + "AutoStream AI Agent - Demo")
    print("="*70)
    print("\nWelcome! I'm your AI assistant for AutoStream.")
    print("Ask me about our pricing, features, or sign up for a plan!")
    print("\nType 'exit' or 'quit' to end the conversation.\n")


def main():
    """Main function"""
    # Check for API key
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("WARNING: GOOGLE_API_KEY environment variable not set.")
        print("Please set it using: export GOOGLE_API_KEY='your-api-key'")
        print("\nYou can also enter it now (it won't be saved):")
        api_key = input("Google API Key: ").strip()
        if not api_key:
            print("ERROR: API key is required. Exiting.")
            sys.exit(1)
    
    # Initialize agent
    print("\nInitializing agent...")
    try:
        agent = AutoStreamAgent(api_key=api_key)
        print("Agent ready!\n")
    except Exception as e:
        print(f"ERROR: Failed to initialize agent: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Print welcome
    print_welcome()
    
    # Conversation loop
    thread_id = "demo_session"
    
    while True:
        try:
            # Get user input
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            # Check for exit commands
            if user_input.lower() in ['exit', 'quit', 'bye']:
                print("\nThank you for chatting with AutoStream! Goodbye!\n")
                break
            
            # Get agent response
            print("\nAgent: ", end="", flush=True)
            response = agent.chat(user_input, thread_id=thread_id)
            print(response)
            print()
            
        except KeyboardInterrupt:
            print("\n\nConversation interrupted. Goodbye!\n")
            break
        except Exception as e:
            print(f"\nERROR: {e}\n")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()

