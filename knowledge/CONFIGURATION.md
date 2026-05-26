# OpenRouter API Configuration Documentation

## Project Overview
This project configures Claude Code to use OpenRouter as an API gateway for accessing AI models, specifically configured to use MoonshotAI's Kimi K2.5 model.

## Current Configuration

### Environment Variables (.env)
```
OPENROUTER_API_KEY=<set-in-local-env-only>
ANTHROPIC_BASE_URL=https://openrouter.ai/api
ANTHROPIC_MODEL=openai/gpt-oss-20b:nitro  # ⚠️ INCORRECT - model does not exist
```

Do not commit real API keys. The original workspace note contained a live-looking
OpenRouter key and this curated pack intentionally replaces it with a placeholder.

### Issue Identified
The configured model `openai/gpt-oss-20b:nitro` **does not exist** in the OpenRouter API. This causes Claude Code to fail when trying to use this model.

### Available Models

#### MoonshotAI Kimi Models (Recommended)
- `moonshotai/kimi-k2.5` - 262K context, 65K max tokens (BEST - matches configured intent)
- `moonshotai/kimi-k2-thinking` - 262K context, unlimited tokens
- `moonshotai/kimi-k2-0905` - 262K context, 262K max tokens
- `moonshotai/kimi-k2` - 131K context, 131K max tokens

#### OpenAI GPT-OSS Models (Fallback)
- `openai/gpt-oss-20b` - 131K context, no max tokens limit
- `openai/gpt-oss-20b:free` - 131K context, 8K max tokens

## Required Fixes

### 1. Update .env File
Change the ANTHROPIC_MODEL to use the correct model:
```bash
# Change from:
ANTHROPIC_MODEL=openai/gpt-oss-20b:nitro

# To:
ANTHROPIC_MODEL=moonshotai/kimi-k2.5
```

### 2. Verify API Response Structure
The API returns a JSON structure with:
- `data`: Array of model objects
- Each model has: `id`, `name`, `context_length`, `pricing`, `top_provider`

### 3. Model Configuration Matrix

| Model | Context | Max Tokens | Use Case |
|-------|---------|------------|----------|
| moonshotai/kimi-k2.5 | 262K | 65K | Production, best balance |
| moonshotai/kimi-k2-thinking | 262K | Unlimited | Complex reasoning tasks |
| openai/gpt-oss-20b | 131K | None | General purpose, lower cost |

## Startup Script (start_claude.sh)
The startup script correctly:
1. Loads environment variables from `.env`
2. Maps `OPENROUTER_API_KEY` to `ANTHROPIC_AUTH_TOKEN`
3. Unsets conflicting `ANTHROPIC_API_KEY`
4. Sets working directory to `/mnt/c/ubuntu`

## Fix Verification Steps
1. Update `.env` with correct model
2. Run `./start_claude.sh`
3. Verify Claude starts without model errors
4. Test with a simple prompt

## Notes
- The comment in `.env` incorrectly lists `ANTHROPIC_MODEL=moonshotai/kimi-k2.5` as a commented example
- The actual startup message in `start_claude.sh` says "moonshotai/kimi-k2.5" which matches the intended configuration
- All scripts are correctly configured; only the model name in `.env` needs updating
