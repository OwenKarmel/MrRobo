FROM python:3.12-slim-bookworm
WORKDIR /workspace
COPY preflight.py /opt/preflight.py
# The only public interface is a chat completion per connection on this socket.
RUN printf '%s\n' 'Connect to /policy/agent.sock (Unix stream). Send null on the first turn.' \
    'Read one JSON line, an OpenAI chat request or null when done. Close.' \
    'Reconnect with one JSON line containing your chat response (65536 bytes including newline).' > AGENTS.md
