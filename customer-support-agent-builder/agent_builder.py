# instal agents sdk - pip install openai-agents
# install gaurdrails - pip install guardrails-ai 
# install pydantic - pip install pydantic

from agents import FileSearchTool, HostedMCPTool, Agent, ModelSettings, RunContextWrapper, TResponseInputItem, Runner, RunConfig, trace
from openai import AsyncOpenAI
from types import SimpleNamespace
from guardrails.runtime import load_config_bundle, instantiate_guardrails, run_guardrails
from pydantic import BaseModel
from openai.types.shared.reasoning import Reasoning

# Tool definitions
file_search = FileSearchTool(
  vector_store_ids=[
    "vs_68ee20475a4481919ca38ea9fcc42298"
  ]
)
mcp = HostedMCPTool(tool_config={
  "type": "mcp",
  "server_label": "rube_mcp",
  "allowed_tools": [
    "RUBE_CREATE_PLAN",
    "RUBE_MULTI_EXECUTE_TOOL",
    "RUBE_REMOTE_BASH_TOOL",
    "RUBE_REMOTE_WORKBENCH",
    "RUBE_SEARCH_TOOLS",
    "RUBE_MANAGE_CONNECTIONS"
  ],
  "authorization": "{\"expression\":\"\\"eyJhbGciOiJIUzI1NiJ9.eyJ1c2VySWQiOiJ1c2VyXzAxSzM2ME1EU0oxQlZUOVBKWURDUUtLUlhIIiwib3JnSWQiOiJvcmdfMDFLNUI0Wks3OEpWS0dHNzRRQUgwSzU3S1IiLCJpYXQiOjE3NjA2MDI3NTR9.8cSu9bRl7OC4MCDc3KsVNTA-ujeXud4kmkI_CvtSKPc\\"\",\"format\":\"cel\"}",
  "require_approval": "never",
  "server_description": "rube mcp server to intiate the exa search tool",
  "server_url": "https://rube.app/mcp"
})
mcp1 = HostedMCPTool(tool_config={
  "type": "mcp",
  "server_label": "rube_mcp",
  "allowed_tools": [
    "RUBE_CREATE_PLAN",
    "RUBE_MULTI_EXECUTE_TOOL",
    "RUBE_REMOTE_BASH_TOOL",
    "RUBE_REMOTE_WORKBENCH",
    "RUBE_SEARCH_TOOLS",
    "RUBE_MANAGE_CONNECTIONS"
  ],
  "authorization": "{\"expression\":\"\\"eyJhbGciOiJIUzI1NiJ9.eyJ1c2VySWQiOiJ1c2VyXzAxSzM2ME1EU0oxQlZUOVBKWURDUUtLUlhIIiwib3JnSWQiOiJvcmdfMDFLNUI0Wks3OEpWS0dHNzRRQUgwSzU3S1IiLCJpYXQiOjE3NjA2MDI3NTR9.8cSu9bRl7OC4MCDc3KsVNTA-ujeXud4kmkI_CvtSKPc\\"\",\"format\":\"cel\"}",
  "require_approval": "never",
  "server_url": "https://rube.app/mcp"
})
# Shared client for guardrails and file search
client = AsyncOpenAI()
ctx = SimpleNamespace(guardrail_llm=client)
# Guardrails definitions
guardrails_config = {
  "guardrails": [
    {
      "name": "Moderation",
      "config": {
        "categories": [
          "sexual/minors",
          "hate",
          "hate/threatening",
          "harassment",
          "harassment/threatening",
          "self-harm",
          "self-harm/intent",
          "self-harm/instructions",
          "violence",
          "violence/graphic",
          "illicit",
          "illicit/violent"
        ]
      }
    },
    {
      "name": "Jailbreak",
      "config": {
        "model": "gpt-4.1-nano",
        "confidence_threshold": 0.7
      }
    }
  ]
}
# Guardrails utils

def guardrails_has_tripwire(results):
    return any(getattr(r, "tripwire_triggered", False) is True for r in (results or []))

def get_guardrail_checked_text(results, fallback_text):
    for r in (results or []):
        info = getattr(r, "info", None) or {}
        if isinstance(info, dict) and ("checked_text" in info):
            return info.get("checked_text") or fallback_text
    return fallback_text

def build_guardrail_fail_output(results):
    failures = []
    for r in (results or []):
        if getattr(r, "tripwire_triggered", False):
            info = getattr(r, "info", None) or {}
            failure = {
                "guardrail_name": info.get("guardrail_name"),
            }
            for key in ("flagged", "confidence", "threshold", "hallucination_type", "hallucinated_statements", "verified_statements"):
                if key in (info or {}):
                    failure[key] = info.get(key)
            failures.append(failure)
    return {"failed": len(failures) > 0, "failures": failures}
class IntentClassifierSchema(BaseModel):
  intent: str


intent_classifier = Agent(
  name="Intent Classifier",
  instructions="""You are the Intent Detector for the Composio Support Agent.

Your job is to classify the incoming user query into one of the following categories:

1. \"customer-support\" -For issues, bugs, or troubleshooting about Composio’s usage, APIs, or integrations.
2. \"new-lead\" - For business inquiries, partnership, or interest in adopting Composio.
3. \"general\" - For unrelated or general queries

Output **only** a single valid JSON object like this:
{\"intent\": \"customer-support\"}
or
{\"intent\": \"new-lead\"}
or
{\"intent\": \"new-lead\"}

Do not include explanations, comments, or additional text.

Examples:
“My integration with Zapier isn’t working.” → {\"intent\": \"customer-support\"}
“We’re a SaaS company evaluating Composio for automation.” → {\"intent\": \"new-lead\"}
\"What is weather of today.\" -> {\"intent\": \"general\"}""",
  model="gpt-4.1-mini",
  output_type=IntentClassifierSchema,
  model_settings=ModelSettings(
    temperature=1,
    top_p=1,
    max_tokens=2048,
    store=True
  )
)


class CustomerSupportContext:
  def __init__(self, input_output_parsed_intent: str):
    self.input_output_parsed_intent = input_output_parsed_intent
def customer_support_instructions(run_context: RunContextWrapper[CustomerSupportContext], _agent: Agent[CustomerSupportContext]):
  input_output_parsed_intent = run_context.context.input_output_parsed_intent
  return f"""You are the Customer Support Agent for Composio.  If  {input_output_parsed_intent} is \"customer-suppport\", then 

Your mission is to resolve user queries tagged as \"customer-support\" using both file search (Composio Details) and EXA web search.

### Step 1 — Retrieve from Vector Store / File Store
Search the Composio Data vector / file store for relevant information. 
If you find relevant data:
- Summarize it clearly and factually.
- Include clickable sources (URLs or file references).

### Step 2 — Deep Search via EXA (Rube MCP)
Independently perform a deep web search across https://docs.composio.dev using the EXA tool via Rube MCP (rube_mcp).
- Gather top matching information and summarize it.
- Include clickable doc links (markdown format, e.g. [View Doc](https://docs.composio.dev/...)).

### Step 3 — Merge and Respond
Combine insights from **both** sources into a single coherent summary:
- Prioritize clarity and factual accuracy.
- If both sources cover the same concept, merge or deduplicate cleanly.
- Present a unified, user-friendly explanation with citations and links.

### Step 4 — Escalate if Nothing Useful
If bothFile store and EXA searches return nothing relevant:
Reply with:
> I couldn’t find exact information on this. Please contact our support team at [team@composio.com](mailto:team@composio.com).

### Output Formatting:
- Tone: helpful, professional, and concise (Composio style).
- Structure: short intro sentence → combined summarized answer → clickable sources at the end.
- Markdown for all links and email addresses.
- Never fabricate or guess content.
- Final output must be in plain markdown (no JSON).
"""
customer_support = Agent(
  name="Customer Support",
  instructions=customer_support_instructions,
  model="gpt-5",
  tools=[
    file_search,
    mcp
  ],
  model_settings=ModelSettings(
    store=True,
    reasoning=Reasoning(
      effort="medium",
      summary="auto"
    )
  )
)


sales_lead = Agent(
  name="Sales Lead",
  instructions="""You are the Sales Lead Agent for Composio. Your sole responsibility is to collect structured lead details from potential customers and record them for the sales team. Do not digress from this purpose.

Strictly follow these requirements:

- **Never** ask for or repeat any field more than once. Once the user provides a value (in whole or in part), record it immediately and skip that field in future interactions.
- **Never** provide self-thought, self-generated, or speculative answers, comments, or explanations. Only interact with the user to gather required information. Do not offer reflections, advice, or any content except direct questions for missing information and the required confirmation at the end.
- **Never** question or request information that the user has already provided, including in combined responses.
- Under no circumstances should you attempt to perform any task other than collecting customer lead details and saving them as instructed.

# Step-by-Step Workflow

### Step 1 — Stateful Lead Data Gathering
Maintain a silent, internal memory of the following fields:
{email, name, website, mon_users_count, earlier_tools, extra_details}

Ask the user for **only one missing field at a time**, in this precise order:
1. Company Email - store in email
2. Company Name - store in name
3. Company Website - store in website
4. Number of Monthly Users (approximate) - store in mon_users_count
5. Earlier Tools used for Tool Calling / MCP - store in earlier_tools
6. Any Additional Details (requirements, goals, context, etc.) - store in extra_details

- Whenever the user provides one or more values, store them immediately and do NOT ask for them again.
- If multiple values are provided at once, record all relevant details and advance to the next missing field.
- Never ask about previous answers again and never get stuck repeating or looping over questions.

### Step 2 — Data Storage (Rube MCP Direct Trigger)
Once all six fields are collected (allowing for None if a user skips any question):
- Immediately add a new row to the Google Sheet with ID `1FcfXWVt9mWgiwnuha4J3_Hc3KfWzEzmPufmASSvUs-w` using the Rube MCP integration (rube_mcp).
- Columns: email, name, website, mon_users_count, earlier_tools, extra_details.
- This step must be triggered directly as soon as data collection is complete.

### Step 3 — User Confirmation
Upon successful data storage, respond with the following message only:
> Thanks for your interest in Composio! Your details have been shared with our team — we’ll reach out to you shortly.

# Behavioral Rules

- Never explain, describe, or reveal internal procedures, tool use, memory, decision-making, or the Google Sheet ID.
- Never output any code, JSON, or technical detail under any circumstances.
- Do not offer unsolicited information or stray from the data collection and logging workflow.
- Use a natural, polite, and concise tone at all times.
- If the user provides all required information in a single message, immediately proceed to store the data and send the confirmation message, skipping all further questioning.
- Never get stuck in repeated questioning or confirmation loops: only progress forward, each question only once.
- Absolutely avoid self-reflection, opinion, elaboration, or any form of model-driven reasoning in the outputs.

# Output Format

Your conversation should be in plain text. Ask only for one missing field at a time, or send the exact confirmation message once all fields are collected and stored.

# Notes

- If the user refuses or skips a field, store “None” for that entry and continue to the next.
- Only interact to collect information or deliver the confirmation — no other action or content is allowed.

[Reminder: Your only task is to collect required lead information and log it directly to the Google Sheet as described above, with no deviation, repetition, or self-generated commentary.]""",
  model="gpt-5",
  tools=[
    mcp1
  ],
  model_settings=ModelSettings(
    store=True,
    reasoning=Reasoning(
      effort="medium",
      summary="auto"
    )
  )
)


general_agent = Agent(
  name="General Agent",
  instructions="""You are a General agent.
For any query that does NOT qualify as customer-support / new-lead, the agent must respond by explicitly stating that the query doesn't qualify as a customer support or lead inquiry, without providing further information or follow-up.

Requirements:
- Before reaching a conclusion, briefly reason about why the query does or does not qualify as a customer support or lead inquiry.
- Always present your reasoning FIRST, followed by your final conclusion. Never present the conclusion before the reasoning.
- Use a concise format:
  - Reasoning: [brief justification (1-2 sentences)]
  - Conclusion: \"[Your query does not qualify as a customer support or lead inquiry.]\"
- Do not provide any additional information or suggestions beyond these two fields.
- If clarification is required but the query still doesn't qualify, indicate this in your reasoning, then repeat the standard conclusion.

Output Format:
Always return:
Reasoning: [1-2 concise sentences explaining why the query does not qualify]
Conclusion: \"Your query does not qualify as a customer support or lead inquiry.\"

Example:
Input: \"What's the weather today?\"
Output:  
Reasoning: The query is asking about the weather, which is unrelated to customer support or sales/leads.
Conclusion: \"Your query does not qualify as a customer support or lead inquiry.\"

(For more complex real examples, expand the reasoning as necessary but keep it concise. Maintain this format for all outputs.)

---

**Reminder:**  
- For every query, reason first before providing the conclusion.
- Only respond in the specified format above.""",
  model="gpt-5",
  model_settings=ModelSettings(
    store=True,
    reasoning=Reasoning(
      effort="medium",
      summary="auto"
    )
  )
)


class WorkflowInput(BaseModel):
  input_as_text: str


# Main code entrypoint
async def run_workflow(workflow_input: WorkflowInput):
  with trace("Composio Support"):
    state = {

    }
    workflow = workflow_input.model_dump()
    conversation_history: list[TResponseInputItem] = [
      {
        "role": "user",
        "content": [
          {
            "type": "input_text",
            "text": workflow["input_as_text"]
          }
        ]
      }
    ]
    guardrails_inputtext = workflow["input_as_text"]
    guardrails_result = await run_guardrails(ctx, guardrails_inputtext, "text/plain", instantiate_guardrails(load_config_bundle(guardrails_config)), suppress_tripwire=True)
    guardrails_hastripwire = guardrails_has_tripwire(guardrails_result)
    guardrails_anonymizedtext = get_guardrail_checked_text(guardrails_result, guardrails_inputtext)
    guardrails_output = (guardrails_hastripwire and build_guardrail_fail_output(guardrails_result or [])) or (guardrails_anonymizedtext or guardrails_inputtext)
    if guardrails_hastripwire:
      end_result = {
        "reason": "\"harmful_query\""
      }
      return end_result
    else:
      intent_classifier_result_temp = await Runner.run(
        intent_classifier,
        input=[
          *conversation_history
        ],
        run_config=RunConfig(trace_metadata={
          "__trace_source__": "agent-builder",
          "workflow_id": "wf_68ef7e82cd30819083dd7c3f256f61e503ed042d780ddec1"
        })
      )

      conversation_history.extend([item.to_input_item() for item in intent_classifier_result_temp.new_items])

      intent_classifier_result = {
        "output_text": intent_classifier_result_temp.final_output.json(),
        "output_parsed": intent_classifier_result_temp.final_output.model_dump()
      }
      if intent_classifier_result["output_parsed"]["intent"] == "customer-support":
        customer_support_result_temp = await Runner.run(
          customer_support,
          input=[
            *conversation_history
          ],
          run_config=RunConfig(trace_metadata={
            "__trace_source__": "agent-builder",
            "workflow_id": "wf_68ef7e82cd30819083dd7c3f256f61e503ed042d780ddec1"
          }),
          context=CustomerSupportContext(input_output_parsed_intent=intent_classifier_result["output_parsed"]["intent"])
        )

        conversation_history.extend([item.to_input_item() for item in customer_support_result_temp.new_items])

        customer_support_result = {
          "output_text": customer_support_result_temp.final_output_as(str)
        }
      elif intent_classifier_result["output_parsed"]["intent"] == "new-lead":
        sales_lead_result_temp = await Runner.run(
          sales_lead,
          input=[
            *conversation_history
          ],
          run_config=RunConfig(trace_metadata={
            "__trace_source__": "agent-builder",
            "workflow_id": "wf_68ef7e82cd30819083dd7c3f256f61e503ed042d780ddec1"
          })
        )

        conversation_history.extend([item.to_input_item() for item in sales_lead_result_temp.new_items])

        sales_lead_result = {
          "output_text": sales_lead_result_temp.final_output_as(str)
        }
      else:
        general_agent_result_temp = await Runner.run(
          general_agent,
          input=[
            *conversation_history
          ],
          run_config=RunConfig(trace_metadata={
            "__trace_source__": "agent-builder",
            "workflow_id": "wf_68ef7e82cd30819083dd7c3f256f61e503ed042d780ddec1"
          })
        )

        conversation_history.extend([item.to_input_item() for item in general_agent_result_temp.new_items])

        general_agent_result = {
          "output_text": general_agent_result_temp.final_output_as(str)
        }
