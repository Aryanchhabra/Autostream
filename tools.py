"""
Tool definitions for the agent
Includes lead capture functionality
"""

from typing import Dict, Optional
from langchain_core.tools import tool


@tool
def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """
    Capture a lead with user information.
    
    This function should only be called when all three parameters are collected:
    - name: User's full name
    - email: User's email address
    - platform: Creator platform (YouTube, Instagram, TikTok, etc.)
    
    Args:
        name: User's full name
        email: User's email address
        platform: Creator platform they use
        
    Returns:
        Success message
    """
    print(f"\n{'='*60}")
    print(f"Lead captured successfully!")
    print(f"   Name: {name}")
    print(f"   Email: {email}")
    print(f"   Platform: {platform}")
    print(f"{'='*60}\n")
    
    return f"Lead captured successfully: {name}, {email}, {platform}"


def get_lead_capture_tool():
    """Get the lead capture tool"""
    return mock_lead_capture

