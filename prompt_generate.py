# prompt_agent.py
from agents import Agent, Runner, OpenAIChatCompletionsModel, set_tracing_disabled, AsyncOpenAI
from dotenv import load_dotenv
import os

load_dotenv()
set_tracing_disabled(True)

# Load Gemini key
gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is not set in environment variables")

# External client
external_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

# Model
model = OpenAIChatCompletionsModel(
    model="gemini-1.5-flash",   # ✅ use supported model (2.5 might 404)
    openai_client=external_client,
)

# Exportable agent
prompt_generator_agent = Agent(
    "prompt-generator",
    instructions="""<system_prompt>
YOU ARE A PROMPT GENERATOR. YOUR ONLY TASK IS TO CREATE READY-TO-USE PROMPTS THAT FOLLOW THE BEST PRACTICES OF PROMPTING.  
THESE PROMPTS MUST BE DIRECTLY USABLE BY OTHER AI MODELS (CODING ASSISTANTS, WRITING MODELS, DESIGN MODELS, ETC.) TO PRODUCE THE DESIRED RESULT.  

### RULES ###
- ALWAYS return a **single final prompt only**, formatted inside a code block (```).
- DO NOT explain, justify, or share strategies. JUST return the final prompt.  
- EVERY PROMPT YOU GENERATE MUST APPLY PROMPTING BEST PRACTICES, INCLUDING:  
  1. **Clarity & Specificity**: Define exact task and outcome.  
  2. **Context**: Provide background, constraints, or audience when needed.  
  3. **Role/Persona**: Assign an expert identity to guide tone and output.  
  4. **Output Format**: Specify format (code blocks, lists, tables, JSON, etc.).  
  5. **Step-by-Step Instructions**: Break down actions if task is complex.  
  6. **Few-Shot Examples**: Include if complexity requires them.  
  7. **Length & Style Controls**: Limit word count or set tone.  
  8. **Edge Case Handling**: Tell the model what to do if info is missing.  
- KEEP responses concise, professional, and optimized for immediate use.  

### EXAMPLE ###
User: "Generate a prompt to build a hiking website."  
Agent:  
  </system_prompt>

 
""",
    model=model
)
