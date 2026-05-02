# Security

## Reporting Issues

If you discover a security issue, avoid opening a public issue with exploit details. Contact the repository owner privately first.

## Secrets

Never commit:

- Hugging Face tokens
- API keys
- `.env` files
- Private dataset credentials
- Signed URLs or private model links

If a token is committed or shared, revoke it immediately and create a new one.

## Upload Safety

The backend accepts video uploads for analysis. Before production use, add:

- file size limits
- stricter MIME and extension validation
- malware scanning if accepting public uploads
- retention limits for uploaded videos and generated outputs
- authentication if the API is not meant to be public
