"""Built-in demo corpus for the Binance LLM agent demo.

Small, illustrative passages about Binance products and concepts. These are
short summaries written for the demo and are not investment advice.
"""

DOCUMENTS = [
    {
        "id": "bnb-fee-discount",
        "title": "BNB fee discounts",
        "text": (
            "Binance charges trading fees on spot orders. Paying fees with BNB can "
            "reduce the standard fee rate. The discount depends on the user's VIP "
            "tier and on whether BNB fee payment is enabled in account settings."
        ),
    },
    {
        "id": "spot-vs-futures",
        "title": "Spot vs futures trading",
        "text": (
            "Spot trading buys and sells the underlying asset, while futures trading "
            "uses derivative contracts with leverage. Futures positions can be "
            "liquidated, and funding rates are charged periodically on perpetual "
            "contracts."
        ),
    },
    {
        "id": "proof-of-reserves",
        "title": "Proof of reserves",
        "text": (
            "Proof of reserves is a disclosure method where an exchange publishes "
            "auditor-signed balances and Merkle-tree liabilities. It lets users check "
            "that their balances are included, though it is a point-in-time snapshot."
        ),
    },
    {
        "id": "p2p-trading",
        "title": "P2P trading",
        "text": (
            "Binance P2P lets users trade directly with each other using escrow. The "
            "platform holds the crypto until the buyer marks payment as completed; "
            "disputes are reviewed by a support agent."
        ),
    },
    {
        "id": "kyc-aml",
        "title": "KYC and AML checks",
        "text": (
            "Know Your Customer (KYC) verification requires identity documents before "
            "certain limits are raised. Anti-money-laundering (AML) controls monitor "
            "transactions for suspicious patterns and may request source-of-funds "
            "documents."
        ),
    },
    {
        "id": "api-rate-limits",
        "title": "API rate limits",
        "text": (
            "The Binance API applies request weight limits per IP address and per "
            "account. Exceeding the limit returns HTTP 429 or 418, and clients should "
            "back off exponentially and respect the Retry-After header."
        ),
    },
    {
        "id": "bsc-network",
        "title": "BNB Smart Chain",
        "text": (
            "BNB Smart Chain (BSC) is an EVM-compatible blockchain with low gas fees "
            "and fast block times. It uses BNB for gas and supports ERC-20-like "
            "BEP-20 tokens."
        ),
    },
    {
        "id": "earn-staking",
        "title": "Binance Earn staking",
        "text": (
            "Binance Earn offers flexible and locked staking products. Locked "
            "products pay a higher annual yield but cannot be redeemed until the "
            "lock period ends; flexible products can be redeemed at any time."
        ),
    },
]
