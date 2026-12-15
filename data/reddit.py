def parse(post):
    question = (post["title"] + "\n" + (post.get("selftext") or "")).strip()
    answers = [c for c in post["comments"] if c.get("parent_id", "").removeprefix("t3_") == post["id"]
               and c.get("body", "").strip() not in ("", "[removed]", "[deleted]")]
    return dict(question=question, community=post["subreddit"], answers=answers,
                created=post["created_utc"], source="reddit")
