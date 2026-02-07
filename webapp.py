"""
RAG MA Web Application
A comprehensive web interface explaining the RAG MA model, architecture, testing, and evaluation.
"""

import streamlit as st
import json
import os
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from typing import Dict, List, Any

# Page configuration
st.set_page_config(
    page_title="RAG MA - Multi-Agent RAG System",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# World-class minimalistic CSS
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    * {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        -webkit-font-smoothing: antialiased;
        -moz-osx-font-smoothing: grayscale;
    }
    
    .stApp {
        background: linear-gradient(180deg, #fafbfc 0%, #ffffff 100%);
    }
    
    .main {
        padding: 3rem 2rem;
        max-width: 1400px;
        margin: 0 auto;
    }
    
    .main-header {
        font-size: 4.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 0.75rem;
        letter-spacing: -0.03em;
        line-height: 1.1;
        animation: fadeInUp 0.8s ease-out;
    }
    
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .subtitle {
        text-align: center;
        font-size: 1.35rem;
        color: #64748b;
        font-weight: 400;
        margin-bottom: 4rem;
        letter-spacing: -0.01em;
        animation: fadeIn 1s ease-out 0.2s both;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }
    
    .section-header {
        font-size: 2.25rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 4rem;
        margin-bottom: 2rem;
        letter-spacing: -0.02em;
        position: relative;
        padding-bottom: 0.75rem;
    }
    
    .section-header::after {
        content: '';
        position: absolute;
        bottom: 0;
        left: 0;
        width: 60px;
        height: 3px;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        border-radius: 2px;
    }
    
    .subsection-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #1e293b;
        margin-top: 2.5rem;
        margin-bottom: 1.25rem;
        letter-spacing: -0.01em;
    }
    
    .feature-card {
        background: #ffffff;
        padding: 2.5rem;
        border-radius: 20px;
        border: 1px solid rgba(226, 232, 240, 0.8);
        margin: 1.25rem 0;
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05), 0 1px 2px rgba(0, 0, 0, 0.1);
        position: relative;
        overflow: hidden;
    }
    
    .feature-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        transform: scaleX(0);
        transform-origin: left;
        transition: transform 0.4s ease;
    }
    
    .feature-card:hover::before {
        transform: scaleX(1);
    }
    
    .feature-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.08), 0 8px 16px rgba(0, 0, 0, 0.06);
        border-color: rgba(102, 126, 234, 0.3);
    }
    
    .feature-card h3 {
        font-size: 1.35rem;
        font-weight: 600;
        color: #0f172a;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.875rem;
    }
    
    .feature-card p {
        color: #475569;
        line-height: 1.75;
        margin: 0;
        font-size: 1rem;
    }
    
    .metric-card {
        background: #ffffff;
        padding: 2rem;
        border-radius: 16px;
        border: 1px solid rgba(226, 232, 240, 0.8);
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    .metric-card:hover {
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.08);
        transform: translateY(-2px);
    }
    
    .icon {
        width: 28px;
        height: 28px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    
    .info-box {
        background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
        padding: 1.75rem;
        border-radius: 16px;
        border-left: 4px solid #0ea5e9;
        margin: 2rem 0;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    }
    
    .warning-box {
        background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
        padding: 1.75rem;
        border-radius: 16px;
        border-left: 4px solid #f59e0b;
        margin: 2rem 0;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    }
    
    .success-box {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        padding: 1.75rem;
        border-radius: 16px;
        border-left: 4px solid #10b981;
        margin: 2rem 0;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    }
    
    .code-block {
        background: #0f172a;
        color: #e2e8f0;
        padding: 2rem;
        border-radius: 16px;
        overflow-x: auto;
        margin: 1.5rem 0;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(148, 163, 184, 0.1);
    }
    
    .divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, #e2e8f0 50%, transparent);
        margin: 4rem 0;
        border: none;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ffffff 0%, #fafbfc 100%);
        border-right: 1px solid rgba(226, 232, 240, 0.8);
    }
    
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1 {
        color: #0f172a;
        font-weight: 800;
        font-size: 1.75rem;
        letter-spacing: -0.02em;
        margin-bottom: 0.5rem;
    }
    
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #64748b;
        font-size: 0.9rem;
        line-height: 1.6;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: #f1f5f9;
        border-radius: 5px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #cbd5e1 0%, #94a3b8 100%);
        border-radius: 5px;
        border: 2px solid #f1f5f9;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(180deg, #94a3b8 0%, #64748b 100%);
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.625rem 1.75rem;
        font-weight: 600;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 2px 8px rgba(102, 126, 234, 0.25);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.4);
    }
    
    /* Radio button styling */
    [data-testid="stRadio"] label {
        padding: 0.75rem 1rem;
        border-radius: 12px;
        transition: all 0.2s ease;
        margin: 0.25rem 0;
    }
    
    [data-testid="stRadio"] label:hover {
        background: rgba(102, 126, 234, 0.05);
    }
    
    /* Expander styling */
    [data-testid="stExpander"] {
        border: 1px solid rgba(226, 232, 240, 0.8);
        border-radius: 12px;
        margin: 1rem 0;
        background: #ffffff;
    }
    
    [data-testid="stExpander"]:hover {
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
    }
    
    /* Tab styling */
    [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }
    
    [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    
    /* Metric styling */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
        color: #0f172a;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 0.875rem;
        color: #64748b;
        font-weight: 500;
    }
    
    /* Code block styling */
    .stCodeBlock {
        border-radius: 12px;
        border: 1px solid rgba(226, 232, 240, 0.8);
    }
    
    /* Plotly chart container */
    .js-plotly-plot {
        border-radius: 12px;
        overflow: hidden;
    }
    </style>
""", unsafe_allow_html=True)


# Minimalistic SVG Icons
ICONS = {
    "home": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"></path><polyline points="9 22 9 12 15 12 15 22"></polyline></svg>""",
    "architecture": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7" rx="1"></rect><rect x="14" y="3" width="7" height="7" rx="1"></rect><rect x="14" y="14" width="7" height="7" rx="1"></rect><rect x="3" y="14" width="7" height="7" rx="1"></rect></svg>""",
    "code": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 18 22 12 16 6"></polyline><polyline points="8 6 2 12 8 18"></polyline></svg>""",
    "test": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline></svg>""",
    "chart": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"></line><line x1="12" y1="20" x2="12" y2="4"></line><line x1="6" y1="20" x2="6" y2="14"></line></svg>""",
    "lightbulb": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M9 21h6"></path><path d="M12 3a6 6 0 0 0 6 6c0 4-6 10-6 10S6 13 6 9a6 6 0 0 0 6-6z"></path></svg>""",
    "search": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"></circle><path d="m21 21-4.35-4.35"></path></svg>""",
    "database": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"></ellipse><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"></path><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"></path></svg>""",
    "sparkles": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2v20M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"></path></svg>""",
    "check": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>""",
    "x": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>""",
    "diagram": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="2" x2="12" y2="6"></line><line x1="12" y1="18" x2="12" y2="22"></line><line x1="4.93" y1="4.93" x2="7.76" y2="7.76"></line><line x1="16.24" y1="16.24" x2="19.07" y2="19.07"></line><line x1="2" y1="12" x2="6" y2="12"></line><line x1="18" y1="12" x2="22" y2="12"></line><line x1="4.93" y1="19.07" x2="7.76" y2="16.24"></line><line x1="16.24" y1="7.76" x2="19.07" y2="4.93"></line></svg>""",
    "file": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M13 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"></path><polyline points="13 2 13 9 20 9"></polyline></svg>""",
    "settings": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"></circle><path d="M12 1v6m0 6v6m9-9h-6m-6 0H3m15.364 6.364l-4.243-4.243m-4.242 0L5.636 18.364m12.728 0l-4.243-4.243m-4.242 0L5.636 5.636"></path></svg>""",
    "arrow-right": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><line x1="5" y1="12" x2="19" y2="12"></line><polyline points="12 5 19 12 12 19"></polyline></svg>""",
    "layers": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"></polygon><polyline points="2 17 12 22 22 17"></polyline><polyline points="2 12 12 17 22 12"></polyline></svg>""",
    "cpu": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2" ry="2"></rect><rect x="9" y="9" width="6" height="6"></rect><line x1="9" y1="1" x2="9" y2="4"></line><line x1="15" y1="1" x2="15" y2="4"></line><line x1="9" y1="20" x2="9" y2="23"></line><line x1="15" y1="20" x2="15" y2="23"></line><line x1="20" y1="9" x2="23" y2="9"></line><line x1="20" y1="14" x2="23" y2="14"></line><line x1="1" y1="9" x2="4" y2="9"></line><line x1="1" y1="14" x2="4" y2="14"></line></svg>""",
}


def icon(name: str, color: str = "#667eea", size: int = 24) -> str:
    """Return SVG icon HTML with customizable color and size."""
    icon_svg = ICONS.get(name, "")
    if icon_svg:
        # Replace stroke-width and viewBox size if needed
        icon_svg = icon_svg.replace('width="24"', f'width="{size}"')
        icon_svg = icon_svg.replace('height="24"', f'height="{size}"')
        icon_svg = icon_svg.replace('viewBox="0 0 24 24"', f'viewBox="0 0 24 24"')
    return f'<span style="color: {color}; display: inline-flex; align-items: center; justify-content: center; width: {size}px; height: {size}px;">{icon_svg}</span>'


def load_benchmark_results() -> Dict[str, Any]:
    """Load the most recent benchmark results."""
    benchmark_dir = Path("benchmark_results")
    if not benchmark_dir.exists():
        return {}
    
    json_files = list(benchmark_dir.glob("benchmark_results_*.json"))
    if not json_files:
        return {}
    
    latest_file = max(json_files, key=lambda p: p.stat().st_mtime)
    
    try:
        with open(latest_file, 'r') as f:
            return json.load(f)
    except Exception as e:
        st.error(f"Error loading benchmark results: {e}")
        return {}


def render_mermaid_diagram(mermaid_code: str):
    """Render a Mermaid diagram using multiple fallback methods."""
    import base64
    import hashlib
    import streamlit.components.v1 as components
    import json
    
    # Try streamlit-mermaid first if available
    try:
        from streamlit_mermaid import st_mermaid
        st_mermaid(mermaid_code)
        return
    except ImportError:
        pass
    
    # Method 1: Use components.html with Mermaid.js (most reliable)
    try:
        diagram_id = hashlib.md5(mermaid_code.encode()).hexdigest()[:8]
        
        # Properly escape the mermaid code for JavaScript
        # Use JSON encoding to safely embed the code
        mermaid_json = json.dumps(mermaid_code)
        
        # Create HTML with Mermaid.js
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <script src="https://cdn.jsdelivr.net/npm/mermaid@10.6.1/dist/mermaid.min.js"></script>
            <style>
                body {{
                    margin: 0;
                    padding: 1.5rem;
                    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                    background: #fafbfc;
                }}
                .mermaid-wrapper {{
                    background: white;
                    border-radius: 16px;
                    padding: 2rem;
                    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
                    border: 1px solid rgba(226, 232, 240, 0.8);
                    min-height: 300px;
                    display: flex;
                    justify-content: center;
                    align-items: center;
                }}
                .mermaid {{
                    max-width: 100%;
                }}
            </style>
        </head>
        <body>
            <div class="mermaid-wrapper">
                <div class="mermaid" id="mermaid-{diagram_id}"></div>
            </div>
            <script>
                (function() {{
                    const mermaidCode = {mermaid_json};
                    
                    function initMermaid() {{
                        if (typeof mermaid === 'undefined') {{
                            setTimeout(initMermaid, 100);
                            return;
                        }}
                        
                        const config = {{
                            startOnLoad: true,
                            theme: 'default',
                            themeVariables: {{
                                primaryColor: '#667eea',
                                primaryTextColor: '#fff',
                                primaryBorderColor: '#764ba2',
                                lineColor: '#64748b',
                                secondaryColor: '#f8fafc',
                                tertiaryColor: '#e2e8f0',
                                background: '#ffffff',
                                mainBkg: '#ffffff',
                                textColor: '#1e293b',
                                fontFamily: 'Inter, sans-serif'
                            }},
                            flowchart: {{
                                useMaxWidth: true,
                                htmlLabels: true,
                                curve: 'basis'
                            }},
                            sequence: {{
                                diagramMarginX: 50,
                                diagramMarginY: 10,
                                actorMargin: 50
                            }}
                        }};
                        
                        mermaid.initialize(config);
                        
                        // Set the diagram code and let Mermaid auto-render
                        const container = document.getElementById('mermaid-{diagram_id}');
                        if (container) {{
                            container.textContent = mermaidCode;
                            // Trigger render
                            mermaid.contentLoaded();
                        }}
                    }}
                    
                    // Wait for script to load
                    if (document.readyState === 'loading') {{
                        document.addEventListener('DOMContentLoaded', initMermaid);
                    }} else {{
                        initMermaid();
                    }}
                }})();
            </script>
        </body>
        </html>
        """
        
        # Use components.html for proper JavaScript execution
        components.html(html_content, height=500, scrolling=False)
        
        # Also provide code view in expander
        with st.expander("View Diagram Code", expanded=False):
            st.code(mermaid_code, language="mermaid")
        return
        
    except Exception as e:
        pass
    
    # Method 2: Use mermaid.ink API as fallback
    try:
        # Clean and prepare the mermaid code
        cleaned_code = mermaid_code.strip()
        
        # Encode using base64url (URL-safe base64, no padding)
        mermaid_bytes = cleaned_code.encode('utf-8')
        encoded = base64.urlsafe_b64encode(mermaid_bytes).decode('utf-8').rstrip('=')
        
        # Create the mermaid.ink URL (SVG format)
        mermaid_url = f"https://mermaid.ink/img/{encoded}?theme=default"
        
        # Display the image
        st.markdown(f"""
        <div style="display: flex; justify-content: center; align-items: center; margin: 2rem 0; padding: 2rem; background: white; border-radius: 16px; box-shadow: 0 4px 12px rgba(0,0,0,0.08); border: 1px solid rgba(226, 232, 240, 0.8); min-height: 200px;">
            <img src="{mermaid_url}" alt="Mermaid Diagram" 
                 style="max-width: 100%; height: auto; border-radius: 8px;" 
                 loading="lazy" />
        </div>
        """, unsafe_allow_html=True)
        
        # Also provide code view in expander
        with st.expander("View Diagram Code", expanded=False):
            st.code(mermaid_code, language="mermaid")
        return
            
    except Exception as e:
        pass
    
    # Final fallback: Show code with instructions
    st.markdown("""
    <div class="info-box">
        <strong>Note:</strong> Diagram rendering requires JavaScript. Please ensure your browser allows JavaScript execution.
    </div>
    """, unsafe_allow_html=True)
    
    with st.expander("View Diagram Code (Mermaid)", expanded=True):
        st.code(mermaid_code, language="mermaid")
    
    st.info("💡 **Tip**: Install `streamlit-mermaid` for better diagram rendering: `pip install streamlit-mermaid`")


def page_overview():
    """Overview page explaining what RAG MA is."""
    st.markdown('<h1 class="main-header">RAG MA</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Retrieval-Augmented Generation Multi-Agent System</p>', unsafe_allow_html=True)
    
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="feature-card">
            <h3>{icon("lightbulb", "#667eea")} Vision</h3>
            <p>A modular, open-source middleware for agentic AI that orchestrates autonomous agents to deliver factual, explainable answers with reduced hallucinations.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="feature-card">
            <h3>{icon("architecture", "#764ba2")} Architecture</h3>
            <p>Three core autonomous agents work together under a central orchestrator: Retriever, Chunk Manager, and Generation agents.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="feature-card">
            <h3>{icon("sparkles", "#f59e0b")} Key Features</h3>
            <p>Multi-hop retrieval, answer validation, source citation, and support for multiple LLM providers (OpenAI, Ollama, Groq, Gemini).</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    
    st.markdown('<h2 class="section-header">What is RAG MA?</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    **RAG MA** stands for **Retrieval-Augmented Generation Multi-Agent System**. It's an advanced RAG system that employs 
    a multi-agent architecture to improve accuracy, reduce hallucinations, and support complex reasoning tasks.
    
    Unlike traditional RAG systems that use simple prompt chaining, RAG MA uses specialized agents for retrieval, 
    chunk management, and generation, each optimized for their specific tasks.
    
    ### Key Innovations
    
    RAG MA introduces several key innovations over traditional RAG systems:
    
    - **Multi-Agent Architecture**: Three specialized agents (Retriever, Chunk Manager, Generation) work collaboratively
    - **Enhanced Retrieval**: Multi-hop retrieval, entity extraction, query expansion, and re-ranking
    - **Hallucination Reduction**: Answer validation, source citation, and strict prompt engineering
    - **Multi-Model Support**: Seamless switching between OpenAI, Ollama, Groq, Gemini, and HuggingFace
    - **Fact-Checking Mode**: Specialized prompts and validation for FEVER-style fact verification
    - **Embedding Model Isolation**: Separate ChromaDB collections per embedding model to prevent dimension mismatches
    """)
    
    st.markdown('<h2 class="section-header">Use Cases</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        <div class="feature-card">
            <h3>{icon("file", "#667eea")} Document Q&A</h3>
            <p>Ask questions about your documents, PDFs, or knowledge base. Perfect for internal documentation, research papers, or technical manuals.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="feature-card">
            <h3>{icon("search", "#764ba2")} Research Assistant</h3>
            <p>Multi-hop reasoning capabilities make RAG MA ideal for research tasks that require connecting information from multiple sources.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="feature-card">
            <h3>{icon("check", "#10b981")} Fact Verification</h3>
            <p>Verify claims against your knowledge base with specialized fact-checking mode. Useful for content moderation and accuracy checking.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="feature-card">
            <h3>{icon("database", "#f59e0b")} Enterprise Knowledge Base</h3>
            <p>Build enterprise-grade knowledge systems with source citations, validation, and support for multiple LLM providers.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<h2 class="section-header">Technology Stack</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    RAG MA is built on a modern, flexible technology stack:
    
    - **Language**: Python 3.9+ with type hints and Pydantic validation
    - **LLM Providers**: OpenAI GPT-4/3.5, Ollama (local), Groq, Gemini, HuggingFace
    - **Vector Database**: ChromaDB with support for FAISS
    - **Embeddings**: OpenAI text-embedding-ada-002 or local models (sentence-transformers)
    - **Dependencies**: Minimal reliance on LangChain/LlamaIndex (focus on our orchestration)
    """)
    
    st.markdown('<h2 class="section-header">Why RAG MA?</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        <div class="feature-card">
            <h3>{icon("x", "#ef4444")} Traditional AI Chatbots</h3>
            <p>Often "make things up" (hallucinations), only rely on training data, no source citations, can't verify information.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="feature-card">
            <h3>{icon("check", "#10b981")} RAG MA System</h3>
            <p>Always checks real documents before answering, cites sources for verification, reduces hallucinations via grounding, supports multi-hop reasoning.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<h2 class="section-header">The Three Agents</h2>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="feature-card">
            <h3>{icon("search", "#667eea")} Retriever Agent</h3>
            <p>Handles knowledge lookup via vector database. Multi-hop retrieval and re-ranking. Query expansion and entity extraction.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="feature-card">
            <h3>{icon("database", "#764ba2")} Chunk Manager Agent</h3>
            <p>Ingests and chunks documents. Manages knowledge store. Handles document lifecycle.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="feature-card">
            <h3>{icon("sparkles", "#f59e0b")} Generation Agent</h3>
            <p>LLM-driven answer generation. Grounding and validation. Hallucination reduction.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<h2 class="section-header">How It Works</h2>', unsafe_allow_html=True)
    
    mermaid_flow = """
    graph LR
        A[User Query] --> B[Orchestrator]
        B --> C[Retriever Agent]
        C --> D[Vector DB]
        D --> C
        C --> B
        B --> E[Generation Agent]
        E --> F[LLM]
        F --> E
        E --> B
        B --> G[Grounded Answer]
        
        style A fill:#667eea,color:#fff
        style B fill:#10b981,color:#fff
        style G fill:#f59e0b,color:#fff
    """
    render_mermaid_diagram(mermaid_flow)


def page_architecture():
    """Architecture page with detailed diagrams."""
    st.markdown('<h1 class="main-header">Architecture</h1>', unsafe_allow_html=True)
    
    st.markdown('<h2 class="section-header">System Overview</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    RAG MA is built on a modular agent architecture where three core autonomous agents work together 
    under the coordination of a central orchestrator.
    """)
    
    mermaid_system = """
    graph TB
        subgraph "User Layer"
            User[User/Application]
        end
        
        subgraph "RAG MA Orchestrator"
            Orchestrator[RAG MA<br/>Central Coordinator]
        end
        
        subgraph "Agent Layer"
            Retriever[Retriever Agent<br/>Multi-hop Retrieval<br/>Re-ranking]
            ChunkManager[Chunk Manager Agent<br/>Document Ingestion<br/>Chunking]
            Generator[Generation Agent<br/>Answer Generation<br/>Validation]
        end
        
        subgraph "Infrastructure Layer"
            VectorStore[Vector Store<br/>ChromaDB]
            EmbedProvider[Embedding Provider<br/>OpenAI/Local]
            TextChunker[Text Chunker<br/>Smart Segmentation]
        end
        
        subgraph "LLM Providers"
            OpenAI[OpenAI GPT-4/3.5]
            Ollama[Ollama Local]
            Groq[Groq API]
            Gemini[Google Gemini]
        end
        
        User --> Orchestrator
        Orchestrator --> Retriever
        Orchestrator --> ChunkManager
        Orchestrator --> Generator
        
        Retriever --> EmbedProvider
        Retriever --> VectorStore
        
        ChunkManager --> EmbedProvider
        ChunkManager --> TextChunker
        ChunkManager --> VectorStore
        
        Generator --> OpenAI
        Generator --> Ollama
        Generator --> Groq
        Generator --> Gemini
        
        style Orchestrator fill:#667eea,stroke:#764ba2,stroke-width:3px,color:#fff
        style Retriever fill:#10b981,stroke:#059669,stroke-width:2px
        style Generator fill:#f59e0b,stroke:#d97706,stroke-width:2px
        style ChunkManager fill:#8b5cf6,stroke:#7c3aed,stroke-width:2px
    """
    render_mermaid_diagram(mermaid_system)
    
    st.markdown('<h2 class="section-header">Query Processing Flow</h2>', unsafe_allow_html=True)
    
    mermaid_sequence = """
    sequenceDiagram
        participant User
        participant Orchestrator
        participant Retriever
        participant EmbedProvider
        participant VectorStore
        participant Generator
        participant LLM
        
        User->>Orchestrator: query("What is...?")
        
        Note over Orchestrator: Step 1: Retrieval
        Orchestrator->>Retriever: retrieve(query, top_k=5)
        Retriever->>EmbedProvider: embed_text(query)
        EmbedProvider-->>Retriever: query_embedding
        Retriever->>VectorStore: search(query_embedding, top_k)
        VectorStore-->>Retriever: [chunk1, chunk2, ..., chunk5]
        
        alt Multi-hop Query
            Retriever->>Retriever: extract_entities()
            Retriever->>Retriever: expand_query()
            Retriever->>VectorStore: search(expanded_query)
            VectorStore-->>Retriever: additional_chunks
        end
        
        Retriever->>Retriever: re-rank(chunks)
        Retriever-->>Orchestrator: ranked_chunks
        
        Note over Orchestrator: Step 2: Generation
        Orchestrator->>Generator: generate(query, chunks)
        Generator->>Generator: format_prompt(query, chunks)
        Generator->>LLM: generate_answer(prompt)
        LLM-->>Generator: answer_text
        Generator->>Generator: validate_answer(answer, chunks)
        Generator-->>Orchestrator: (answer, sources)
        Orchestrator-->>User: Final Answer + Sources
    """
    render_mermaid_diagram(mermaid_sequence)
    
    st.markdown('<h2 class="section-header">Component Details</h2>', unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4 = st.tabs(["Orchestrator", "Retriever Agent", "Chunk Manager", "Generation Agent"])
    
    with tab1:
        st.markdown(f"""
        <h3 class="subsection-header">{icon("architecture", "#667eea")} RAG MA Orchestrator</h3>
        
        <p>The orchestrator is the central coordinator that manages the entire RAG pipeline.</p>
        
        <p><strong>Responsibilities:</strong></p>
        <ul>
            <li>Initialization: Sets up all agents, embedding providers, and vector stores</li>
            <li>Query Processing: Coordinates the retrieve to generate pipeline</li>
            <li>Document Ingestion: Manages document ingestion through ChunkManager</li>
            <li>Configuration Management: Handles dynamic configuration for different models</li>
        </ul>
        
        <p><strong>Key Design Decisions:</strong></p>
        <ol>
            <li><strong>Embedding Model Isolation</strong>: Each embedding model uses a separate ChromaDB collection to prevent dimension mismatches</li>
            <li><strong>Dynamic Provider Selection</strong>: Automatically selects embedding/LLM providers based on configuration</li>
            <li><strong>Unified API</strong>: Single entry point (<code>query()</code>) for all query types</li>
        </ol>
        """, unsafe_allow_html=True)
    
    with tab2:
        st.markdown(f"""
        <h3 class="subsection-header">{icon("search", "#10b981")} Retriever Agent</h3>
        
        <p>The Retriever Agent implements advanced retrieval strategies beyond simple vector similarity.</p>
        
        <p><strong>Features:</strong></p>
        <ol>
            <li><strong>Standard Retrieval</strong>: Vector similarity search using cosine similarity</li>
            <li><strong>Multi-Hop Retrieval</strong>: Entity extraction and query expansion for complex questions requiring multiple documents</li>
            <li><strong>Re-ranking</strong>: Keyword-based re-ranking using Jaccard similarity and keyword overlap for improved precision</li>
            <li><strong>Query Caching</strong>: Caches results for repeated queries to improve performance</li>
        </ol>
        
        <p><strong>Multi-Hop Strategy:</strong></p>
        <ul>
            <li><strong>First hop</strong>: Standard retrieval gets top K/2 chunks based on query embedding</li>
            <li><strong>Entity Extraction</strong>: Extracts entities (capitalized words/phrases) from query and initial results</li>
            <li><strong>Second hop</strong>: Expands query with extracted entities and retrieves additional K/2 chunks</li>
            <li><strong>Combination</strong>: Combines, deduplicates by chunk_id, and re-ranks for final top-K chunks</li>
        </ul>
        
        <p><strong>Re-ranking Algorithm:</strong></p>
        <p>The re-ranking uses a combination of keyword overlap (70% weight) and Jaccard similarity (30% weight) to improve precision beyond vector similarity alone. This helps surface chunks that contain exact keyword matches even if their embeddings are slightly less similar.</p>
        
        <p><strong>Future Enhancements:</strong></p>
        <ul>
            <li>Named Entity Recognition (spaCy, NLTK) for better entity extraction</li>
            <li>LLM-based entity extraction for more accurate entity identification</li>
            <li>Cross-encoder models (e.g., cross-encoder/ms-marco-MiniLM-L-6-v2) for better re-ranking accuracy</li>
            <li>Coreference resolution to handle pronoun references</li>
        </ul>
        """, unsafe_allow_html=True)
    
    with tab3:
        st.markdown(f"""
        <h3 class="subsection-header">{icon("database", "#8b5cf6")} Chunk Manager Agent</h3>
        
        <p>The Chunk Manager Agent handles document ingestion, chunking, and storage in the knowledge base.</p>
        
        <p><strong>Responsibilities:</strong></p>
        <ul>
            <li><strong>Document Ingestion</strong>: Ingests documents (text, markdown, etc.) from files or raw text</li>
            <li><strong>Smart Chunking</strong>: Chunks documents into retrievable pieces using configurable strategies</li>
            <li><strong>Embedding Generation</strong>: Generates embeddings for chunks in batch for efficiency</li>
            <li><strong>Vector Storage</strong>: Stores chunks with embeddings in the vector database (ChromaDB)</li>
            <li><strong>Lifecycle Management</strong>: Manages document lifecycle (create, update, delete)</li>
        </ul>
        
        <p><strong>Chunking Strategy:</strong></p>
        <ol>
            <li><strong>Paragraph Splitting</strong>: Split by paragraphs first to maintain semantic coherence</li>
            <li><strong>Sentence Splitting</strong>: If paragraphs are too long, split by sentences</li>
            <li><strong>Overlap Application</strong>: Apply configurable overlap (default 50 characters) to maintain context between chunks</li>
            <li><strong>Metadata Creation</strong>: Create DocumentChunk objects with metadata (document_id, chunk_index, source, etc.)</li>
        </ol>
        
        <p><strong>Batch Processing:</strong></p>
        <p>Embeddings are generated in batches rather than one-by-one, which significantly improves performance. The chunk manager collects all chunk texts, generates embeddings in a single batch call, and then stores them efficiently.</p>
        
        <p><strong>Metadata Handling:</strong></p>
        <p>ChromaDB requires metadata to be JSON-serializable. The chunk manager sanitizes metadata (converting non-serializable types to strings) before storage to ensure compatibility.</p>
        """, unsafe_allow_html=True)
    
    with tab4:
        st.markdown(f"""
        <h3 class="subsection-header">{icon("sparkles", "#f59e0b")} Generation Agent</h3>
        
        <p>The Generation Agent handles answer generation with multiple LLM providers and hallucination reduction.</p>
        
        <p><strong>Responsibilities:</strong></p>
        <ul>
            <li><strong>Prompt Engineering</strong>: Formats prompts with query and retrieved chunks using specialized templates</li>
            <li><strong>Multi-Provider Support</strong>: Calls LLM from multiple providers (OpenAI, Ollama, Groq, Gemini, HuggingFace) with automatic fallback</li>
            <li><strong>Answer Generation</strong>: Generates grounded answers based on retrieved context</li>
            <li><strong>Answer Validation</strong>: Validates answers against retrieved chunks to reduce hallucinations</li>
            <li><strong>Source Citation</strong>: Ensures answers cite sources for verification</li>
        </ul>
        
        <p><strong>Multi-Provider Priority:</strong></p>
        <ol>
            <li>Groq (if configured and available) - Fast inference</li>
            <li>Gemini (if configured and available) - Google's models</li>
            <li>HuggingFace (if configured and available) - Open-source models</li>
            <li>Ollama/Local (if configured and available) - Privacy-focused</li>
            <li>OpenAI (default fallback) - Most reliable</li>
        </ol>
        
        <p><strong>Validation Process:</strong></p>
        <ol>
            <li><strong>Claim Extraction</strong>: Extract claims from generated answer</li>
            <li><strong>Claim Validation</strong>: Validate each claim against retrieved chunks using semantic similarity</li>
            <li><strong>Source Matching</strong>: Find supporting chunks for each validated claim</li>
            <li><strong>Filtering</strong>: Filter out unsupported claims to reduce hallucinations</li>
            <li><strong>Return</strong>: Return answer with verified sources</li>
        </ol>
        
        <p><strong>Prompt Templates:</strong></p>
        <p>The agent uses different prompt templates for different scenarios:</p>
        <ul>
            <li><strong>Standard Mode</strong>: General Q&A with context and source citation requirements</li>
            <li><strong>Fact-Checking Mode</strong>: Specialized prompts for FEVER-style fact verification</li>
            <li><strong>Multi-Hop Mode</strong>: Prompts that encourage reasoning across multiple documents</li>
        </ul>
        """, unsafe_allow_html=True)


def page_code_explanation():
    """Code explanation page."""
    st.markdown('<h1 class="main-header">Code Explanation</h1>', unsafe_allow_html=True)
    
    st.markdown('<h2 class="section-header">Core Components</h2>', unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4 = st.tabs(["Orchestrator", "Retriever", "Chunk Manager", "Generator"])
    
    with tab1:
        st.markdown(f'<h3 class="subsection-header">{icon("architecture", "#667eea")} RAG MA Orchestrator (`rag_ma/orchestrator.py`)</h3>', unsafe_allow_html=True)
        st.code("""
class RAGMA:
    def __init__(self, config: Optional[RAGMAConfig] = None):
        # Initialize embedding provider (OpenAI or local)
        if self.config.local_model.use_local_embeddings:
            self.embedding_provider = LocalEmbeddingProvider(...)
        else:
            self.embedding_provider = OpenAIEmbeddingProvider(...)
        
        # Initialize vector store with embedding model identifier
        embedding_model_id = self.embedding_provider.get_model_identifier()
        self.vector_store = ChromaVectorStore(..., embedding_model_id=embedding_model_id)
        
        # Initialize agents
        self.retriever = RetrieverAgent(...)
        self.chunk_manager = ChunkManagerAgent(...)
        self.generator = GenerationAgent(...)
    
    def query(self, query: str, top_k: Optional[int] = None, fact_check: bool = False):
        # Step 1: Retrieve relevant chunks
        chunks = self.retriever.retrieve(query, top_k=top_k)
        
        # Step 2: Generate answer
        answer, sources = self.generator.generate(query, chunks, fact_check=fact_check)
        
        return answer, sources
        """, language="python")
        
        st.markdown("""
        **Key Points:**
        - The orchestrator initializes all components based on configuration
        - It coordinates the two-step process: retrieval to generation
        - Provides a unified API for querying the system
        - Handles embedding model isolation by creating separate ChromaDB collections per model
        - Supports dynamic provider selection (OpenAI, local embeddings, etc.)
        """)
        
        st.markdown("""
        **Configuration Example:**
        ```python
        from rag_ma import RAGMA, RAGMAConfig
        
        # Custom configuration
        config = RAGMAConfig(
            local_model=LocalModelConfig(
                use_local_embeddings=True,
                local_embedding_model="all-MiniLM-L6-v2"
            )
        )
        
        rag = RAGMA(config=config)
        ```
        """)
    
    with tab2:
        st.markdown(f'<h3 class="subsection-header">{icon("search", "#10b981")} Retriever Agent (`rag_ma/agents/retriever.py`)</h3>', unsafe_allow_html=True)
        st.code("""
def _multi_hop_retrieve(self, query: str, top_k: int, filters: Optional[Dict]):
    # First hop: standard retrieval
    initial_chunks = self._standard_retrieve(query, top_k // 2, filters)
    
    # Extract entities from initial results
    entities = self._extract_entities(query, initial_chunks)
    
    # Second hop: expand query with entities
    if entities:
        expanded_query = f"{query} {' '.join(entities[:3])}"
        additional_chunks = self._standard_retrieve(expanded_query, top_k // 2, filters)
        
        # Combine and deduplicate
        all_chunks = initial_chunks + additional_chunks
        return unique_chunks[:top_k]
    
    return initial_chunks
        """, language="python")
        
        st.markdown("""
        **Multi-Hop Retrieval Strategy:**
        - First hop retrieves initial chunks based on query
        - Extracts entities (people, places, concepts) from results
        - Second hop expands query with entities for better context
        - Combines and deduplicates results for final retrieval
        
        **Re-ranking Implementation:**
        The re-ranking algorithm uses a hybrid scoring approach:
        - Keyword overlap score (70% weight): Counts matching words between query and chunk
        - Jaccard similarity (30% weight): Measures set similarity of words
        - Combined score determines final ranking
        
        This helps surface chunks with exact keyword matches even if their vector embeddings are slightly less similar.
        """)
    
    with tab3:
        st.markdown(f'<h3 class="subsection-header">{icon("database", "#8b5cf6")} Chunk Manager Agent (`rag_ma/agents/chunk_manager.py`)</h3>', unsafe_allow_html=True)
        st.code("""
def ingest(self, file_path: str, document_id: Optional[str] = None) -> int:
    # Load document content
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # Chunk the text
    chunks = self.chunker.chunk_text(text, document_id=document_id)
    
    # Generate embeddings in batch
    texts = [chunk.content for chunk in chunks]
    embeddings = self.embedding_provider.embed_batch(texts)
    
    # Store in vector database
    self.vector_store.add_chunks(chunks, embeddings)
    
    return len(chunks)
        """, language="python")
        
        st.markdown("""
        **Document Ingestion Process:**
        1. Load document content from file
        2. Chunk text using smart segmentation
        3. Generate embeddings in batch (efficient)
        4. Store chunks with embeddings in vector database
        """)
    
    with tab4:
        st.markdown(f'<h3 class="subsection-header">{icon("sparkles", "#f59e0b")} Generation Agent (`rag_ma/agents/generator.py`)</h3>', unsafe_allow_html=True)
        st.code("""
def generate(self, query: str, chunks: List[DocumentChunk], fact_check: bool = False):
    # Format prompt with context
    prompt = self._format_prompt(query, chunks, fact_check=fact_check)
    
    # Call LLM based on configuration
    if self.config.type == "openai":
        answer = self._generate_openai(prompt)
    elif self.config.type == "ollama":
        answer = self._generate_ollama(prompt)
    # ... other providers
    
    # Validate answer against chunks
    sources = self._validate_answer(answer, chunks)
    
    return answer, sources
        """, language="python")
        
        st.markdown("""
        **Answer Generation Process:**
        1. Format prompt with query and retrieved chunks
        2. Call appropriate LLM provider
        3. Validate generated answer against chunks
        4. Return answer with verified sources
        """)


def page_testing():
    """Testing and evaluation page."""
    st.markdown('<h1 class="main-header">Testing & Evaluation</h1>', unsafe_allow_html=True)
    
    st.markdown('<h2 class="section-header">Testing Framework</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    RAG MA includes comprehensive testing across multiple dimensions:
    
    - **Unit Tests**: Individual component testing (retriever, chunk manager, generator)
    - **Integration Tests**: End-to-end pipeline testing with real queries
    - **Benchmark Tests**: Standard dataset evaluation (HotpotQA, FEVER, Natural Questions)
    - **Regression Tests**: Ensuring system stability across code changes
    - **Performance Tests**: Latency and throughput measurements
    - **Error Handling Tests**: Testing graceful failure modes
    """)
    
    st.markdown("""
    **Test Structure:**
    
    The test suite is organized in the `tests/` directory:
    
    - `test_retriever.py`: Tests for retrieval functionality
    - `test_chunk_manager.py`: Tests for document ingestion and chunking
    - `test_ragma.py`: Integration tests for the full RAG pipeline
    - `test_regression.py`: Regression tests for known issues
    - `test_error_handling.py`: Tests for error scenarios
    - `test_production_load.py`: Load testing for production scenarios
    """)
    
    st.markdown('<h2 class="section-header">Benchmark Datasets</h2>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="feature-card">
            <h3>{icon("test", "#667eea")} HotpotQA</h3>
            <p><strong>Purpose:</strong> Multi-hop question answering<br>
            <strong>Focus:</strong> Complex reasoning requiring multiple documents<br>
            <strong>Metrics:</strong> Accuracy, F1 Score, Latency</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="feature-card">
            <h3>{icon("test", "#764ba2")} FEVER</h3>
            <p><strong>Purpose:</strong> Fact verification<br>
            <strong>Focus:</strong> Verifying claims against evidence<br>
            <strong>Metrics:</strong> Accuracy, Exact Match Rate</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="feature-card">
            <h3>{icon("test", "#f59e0b")} Natural Questions</h3>
            <p><strong>Purpose:</strong> Real-world QA<br>
            <strong>Focus:</strong> Questions from Google Search<br>
            <strong>Metrics:</strong> Answer quality, relevance</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<h2 class="section-header">Test Results</h2>', unsafe_allow_html=True)
    
    benchmark_data = load_benchmark_results()
    
    if benchmark_data and "models" in benchmark_data:
        st.markdown('<h3 class="subsection-header">Latest Benchmark Results</h3>', unsafe_allow_html=True)
        
        for model_name, model_data in benchmark_data["models"].items():
            with st.expander(f"Model: {model_name}", expanded=True):
                config = model_data.get("config", {})
                st.markdown(f"**Type**: {config.get('type', 'N/A')} | **Model**: {config.get('model', 'N/A')}")
                
                if "hotpotqa" in model_data:
                    hotpot = model_data["hotpotqa"]
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Accuracy", f"{hotpot.get('accuracy', 0)*100:.1f}%")
                    with col2:
                        st.metric("F1 Score", f"{hotpot.get('avg_f1', 0):.3f}")
                    with col3:
                        st.metric("Avg Latency", f"{hotpot.get('avg_latency_ms', 0)/1000:.2f}s")
                    with col4:
                        st.metric("Total Questions", hotpot.get('total_questions', 0))
                
                if "fever" in model_data:
                    fever = model_data["fever"]
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Accuracy", f"{fever.get('accuracy', 0)*100:.1f}%")
                    with col2:
                        st.metric("Exact Match", f"{fever.get('exact_match_rate', 0)*100:.1f}%")
                    with col3:
                        st.metric("Avg Latency", f"{fever.get('avg_latency_ms', 0)/1000:.2f}s")
    else:
        st.markdown('<div class="info-box">No benchmark results found. Run benchmarks to see results here.</div>', unsafe_allow_html=True)
    
    st.markdown('<h2 class="section-header">Testing Philosophy</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    **Our testing approach focuses on:**
    
    1. **Real-world Scenarios**: Testing on actual user queries and datasets
    2. **Multiple Metrics**: Not just accuracy, but also latency, groundedness, and hallucination rates
    3. **Continuous Evaluation**: Regular benchmarking to catch regressions
    4. **Multi-Model Support**: Testing across different LLM providers
    5. **Reproducibility**: All tests are deterministic and can be run locally
    6. **Coverage**: Aiming for high test coverage across all components
    """)
    
    st.markdown('<h2 class="section-header">Metrics Explained</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Accuracy Metrics:**
        - **Exact Match (EM)**: Percentage of answers that exactly match the ground truth
        - **F1 Score**: Harmonic mean of precision and recall for answer tokens
        - **Accuracy**: Overall correctness of answers (binary classification)
        
        **Performance Metrics:**
        - **Average Latency**: Mean time to process a query
        - **P95 Latency**: 95th percentile latency (handles outliers)
        - **Throughput**: Queries processed per second
        """)
    
    with col2:
        st.markdown("""
        **Quality Metrics:**
        - **Groundedness**: How well answers are supported by retrieved chunks
        - **Hallucination Rate**: Percentage of unsupported claims in answers
        - **Retrieval Recall**: Percentage of relevant chunks retrieved
        
        **Benchmark-Specific:**
        - **HotpotQA**: Multi-hop reasoning accuracy
        - **FEVER**: Fact verification accuracy
        - **Natural Questions**: Real-world QA performance
        """)


def page_benchmarks():
    """Benchmark results visualization page."""
    st.markdown('<h1 class="main-header">Benchmark Results</h1>', unsafe_allow_html=True)
    
    benchmark_data = load_benchmark_results()
    
    if not benchmark_data or "models" not in benchmark_data:
        st.markdown('<div class="warning-box">No benchmark results available. Please run benchmarks first.</div>', unsafe_allow_html=True)
        return
    
    st.markdown('<h2 class="section-header">Performance Overview</h2>', unsafe_allow_html=True)
    
    models = []
    hotpot_accuracy = []
    hotpot_f1 = []
    hotpot_latency = []
    fever_accuracy = []
    fever_latency = []
    
    for model_name, model_data in benchmark_data["models"].items():
        models.append(model_name)
        
        if "hotpotqa" in model_data:
            hotpot = model_data["hotpotqa"]
            hotpot_accuracy.append(hotpot.get("accuracy", 0) * 100)
            hotpot_f1.append(hotpot.get("avg_f1", 0))
            hotpot_latency.append(hotpot.get("avg_latency_ms", 0) / 1000)
        else:
            hotpot_accuracy.append(0)
            hotpot_f1.append(0)
            hotpot_latency.append(0)
        
        if "fever" in model_data:
            fever = model_data["fever"]
            fever_accuracy.append(fever.get("accuracy", 0) * 100)
            fever_latency.append(fever.get("avg_latency_ms", 0) / 1000)
        else:
            fever_accuracy.append(0)
            fever_latency.append(0)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<h3 class="subsection-header">HotpotQA Accuracy</h3>', unsafe_allow_html=True)
        fig = go.Figure(data=[
            go.Bar(x=models, y=hotpot_accuracy, marker_color='#667eea', marker_line_color='#764ba2', marker_line_width=1.5)
        ])
        fig.update_layout(
            yaxis_title="Accuracy (%)",
            xaxis_title="Model",
            height=400,
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family='Inter', size=12),
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown('<h3 class="subsection-header">HotpotQA F1 Score</h3>', unsafe_allow_html=True)
        fig = go.Figure(data=[
            go.Bar(x=models, y=hotpot_f1, marker_color='#764ba2', marker_line_color='#667eea', marker_line_width=1.5)
        ])
        fig.update_layout(
            yaxis_title="F1 Score",
            xaxis_title="Model",
            height=400,
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family='Inter', size=12),
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown('<h3 class="subsection-header">Average Latency (HotpotQA)</h3>', unsafe_allow_html=True)
        fig = go.Figure(data=[
            go.Bar(x=models, y=hotpot_latency, marker_color='#f59e0b', marker_line_color='#d97706', marker_line_width=1.5)
        ])
        fig.update_layout(
            yaxis_title="Latency (seconds)",
            xaxis_title="Model",
            height=400,
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family='Inter', size=12),
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col4:
        st.markdown('<h3 class="subsection-header">FEVER Accuracy</h3>', unsafe_allow_html=True)
        fig = go.Figure(data=[
            go.Bar(x=models, y=fever_accuracy, marker_color='#8b5cf6', marker_line_color='#7c3aed', marker_line_width=1.5)
        ])
        fig.update_layout(
            yaxis_title="Accuracy (%)",
            xaxis_title="Model",
            height=400,
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family='Inter', size=12),
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown('<h2 class="section-header">Detailed Results</h2>', unsafe_allow_html=True)
    
    for model_name, model_data in benchmark_data["models"].items():
        with st.expander(f"{model_name} - Complete Results", expanded=False):
            st.json(model_data)


def page_design_philosophy():
    """Design philosophy and thinking behind RAG MA."""
    st.markdown('<h1 class="main-header">Design Philosophy</h1>', unsafe_allow_html=True)
    
    st.markdown('<h2 class="section-header">The Thinking Behind RAG MA</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    RAG MA was designed with several core principles in mind:
    """)
    
    st.markdown(f'<h3 class="subsection-header">{icon("lightbulb", "#667eea")} Modularity & Extensibility</h3>', unsafe_allow_html=True)
    
    st.markdown("""
    **Why Multi-Agent Architecture?**
    
    Traditional RAG systems often mix concerns - retrieval, chunking, and generation are tightly coupled. 
    RAG MA separates these into independent agents because:
    
    - **Independent Evolution**: Each agent can be improved without affecting others
    - **Easy Swapping**: Want a different vector store? Just swap the implementation
    - **Testing**: Each agent can be tested in isolation
    - **Scalability**: Agents can be distributed across services if needed
    """)
    
    st.markdown(f'<h3 class="subsection-header">{icon("check", "#10b981")} Hallucination Reduction</h3>', unsafe_allow_html=True)
    
    st.markdown("""
    **The Problem:**
    LLMs are prone to "hallucinating" - generating plausible-sounding but incorrect information.
    
    **Our Solution:**
    - **Strict Grounding**: Answers must be supported by retrieved chunks
    - **Source Citation**: Every answer includes source references
    - **Answer Validation**: Claims are validated against retrieved context
    - **Fact-Checking Mode**: Specialized prompts for verification tasks
    """)
    
    st.markdown(f'<h3 class="subsection-header">{icon("diagram", "#764ba2")} Multi-Hop Reasoning</h3>', unsafe_allow_html=True)
    
    st.markdown("""
    **The Challenge:**
    Complex questions require information from multiple documents. Simple vector search often misses 
    the connections between documents.
    
    **Our Approach:**
    - **Entity Extraction**: Identify key entities from initial retrieval
    - **Query Expansion**: Expand query with extracted entities
    - **Multi-Hop Retrieval**: Retrieve additional chunks based on expanded query
    - **Re-ranking**: Combine and rank all retrieved chunks
    """)
    
    st.markdown(f'<h3 class="subsection-header">{icon("sparkles", "#f59e0b")} Provider Agnostic</h3>', unsafe_allow_html=True)
    
    st.markdown("""
    **Why Support Multiple LLM Providers?**
    
    - **Flexibility**: Use OpenAI for production, Ollama for development
    - **Cost Optimization**: Different providers have different pricing
    - **Performance**: Some providers are faster for certain tasks
    - **Privacy**: Local models (Ollama) keep data on-premise
    """)
    
    st.markdown('<h2 class="section-header">Comparison with Traditional RAG</h2>', unsafe_allow_html=True)
    
    comparison_mermaid = """
    graph TB
        subgraph "Traditional RAG"
            RAG_Query[Query] --> RAG_Embed[Embed Query]
            RAG_Embed --> RAG_Search[Vector Search]
            RAG_Search --> RAG_Retrieve[Retrieve Top-K]
            RAG_Retrieve --> RAG_LLM[LLM Generation]
        end
        
        subgraph "RAG MA"
            RAGMA_Query[Query] --> RAGMA_MultiHop[Multi-Hop Retrieval]
            RAGMA_MultiHop --> RAGMA_Entity[Entity Extraction]
            RAGMA_Entity --> RAGMA_Expand[Query Expansion]
            RAGMA_Expand --> RAGMA_Search[Vector Search]
            RAGMA_Search --> RAGMA_Rerank[Re-ranking]
            RAGMA_Rerank --> RAGMA_LLM[Multi-Provider LLM]
            RAGMA_LLM --> RAGMA_Validate[Answer Validation]
            RAGMA_Validate --> RAGMA_Return[Answer + Sources]
        end
        
        style RAG_LLM fill:#f59e0b
        style RAGMA_LLM fill:#f59e0b
        style RAGMA_Validate fill:#10b981
    """
    render_mermaid_diagram(comparison_mermaid)
    
    st.markdown('<h2 class="section-header">Key Design Decisions</h2>', unsafe_allow_html=True)
    
    decisions = [
        {
            "title": "Separate ChromaDB collections per embedding model",
            "reason": "Prevents dimension mismatches and allows using different embedding models simultaneously"
        },
        {
            "title": "Batch embedding generation",
            "reason": "Significantly faster than embedding chunks one-by-one"
        },
        {
            "title": "Keyword-based re-ranking",
            "reason": "Simple but effective way to improve precision beyond vector similarity"
        },
        {
            "title": "Answer validation step",
            "reason": "Catches hallucinations by verifying claims against retrieved context"
        },
        {
            "title": "Unified configuration system",
            "reason": "Single source of truth for all settings, easy to switch between providers"
        }
    ]
    
    for i, decision in enumerate(decisions, 1):
        with st.expander(f"Decision {i}: {decision['title']}"):
            st.markdown(decision['reason'])


def main():
    """Main application entry point."""
    
    # Sidebar navigation
    st.sidebar.markdown("""
    <div style="padding: 1rem 0;">
        <h1 style="font-size: 1.75rem; font-weight: 700; color: #1e293b; margin-bottom: 0.5rem;">RAG MA</h1>
        <p style="color: #64748b; font-size: 0.9rem; margin: 0;">Multi-Agent RAG System</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.sidebar.markdown("---")
    
    pages = {
        "Overview": (page_overview, "home"),
        "Architecture": (page_architecture, "architecture"),
        "Code Explanation": (page_code_explanation, "code"),
        "Testing & Evaluation": (page_testing, "test"),
        "Benchmarks": (page_benchmarks, "chart"),
        "Design Philosophy": (page_design_philosophy, "lightbulb"),
    }
    
    # Navigation with icons
    st.sidebar.markdown('<div style="margin-bottom: 1.5rem; font-weight: 600; color: #334155; font-size: 0.875rem; text-transform: uppercase; letter-spacing: 0.05em;">Navigation</div>', unsafe_allow_html=True)
    
    # Create navigation items with visual icons
    nav_items = []
    for key, (func, icon_name) in pages.items():
        nav_items.append((key, icon_name))
    
    selected = st.sidebar.radio(
        "Pages",
        [item[0] for item in nav_items],
        label_visibility="collapsed",
        format_func=lambda x: f"  {x}"  # Add spacing for visual alignment
    )
    
    # Display selected page
    pages[selected][0]()
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    <div style="padding: 1rem 0; color: #64748b; font-size: 0.85rem;">
        <p style="margin: 0.5rem 0;"><strong>RAG MA</strong></p>
        <p style="margin: 0.5rem 0;">Retrieval-Augmented Generation<br>Multi-Agent System</p>
        <p style="margin: 1rem 0 0.5rem 0;"><strong>Links</strong></p>
        <p style="margin: 0.25rem 0;"><a href="https://github.com/yourusername/rag-ma" style="color: #667eea; text-decoration: none;">GitHub Repository</a></p>
        <p style="margin: 0.25rem 0;"><a href="docs/" style="color: #667eea; text-decoration: none;">Documentation</a></p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
