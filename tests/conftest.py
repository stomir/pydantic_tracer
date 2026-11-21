import os

# The first agent creation prints a Logfire advertisement; it is noise in test output.
os.environ.setdefault('PYDANTIC_AI_NO_BANNER', '1')
