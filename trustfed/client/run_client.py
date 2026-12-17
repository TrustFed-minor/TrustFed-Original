"""Start the trusted relay for all three isolated local workers."""

from trustfed.client.node import run_banks

if __name__ == "__main__":
    run_banks()
