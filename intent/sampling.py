from .population import sampled


def sample(context, k, complete, n=20):
    draws = [int(complete("Sample one likely asker intent. Return only its integer ID.\n"
                          + context)) for _ in range(n)]
    if any(i < 0 or i >= k for i in draws):
        raise ValueError("Unknown sampled intent")
    return sampled(k, draws)
