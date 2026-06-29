# AWS Setup

The app can run as a text-chat FastAPI service with optional AWS observability.

Configuration:

- `AWS_REGION` or `AWS_DEFAULT_REGION`
- `S3_BUCKET` for transcript/log uploads
- `CLOUDWATCH_NAMESPACE` for metrics
- `LLM_BASE_URL`, `LLM_MODEL`, and related vLLM settings
- `DASHBOARD_USER` and `DASHBOARD_PASSWORD` for the live dashboard

Deployment outline:

1. Start or connect to the vLLM host.
2. Start the FastAPI app with the desired environment variables.
3. Verify `/health`.
4. Create a chat session and send a message through `/api/chat/sessions` endpoints.
5. Confirm optional S3/CloudWatch activity if those variables are set.