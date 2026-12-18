"""Continue an exhausted session without replaying its completed tool round."""

from example_support import OUTPUT, TASK, build_agent, print_result


def main():
    checkpoint = OUTPUT / "resume.json"
    first = build_agent(max_steps=1).run(TASK, checkpoint=checkpoint)
    print("First budget:", first.status.value, "after", first.session.steps, "model round")
    resumed = build_agent(max_steps=4).resume(checkpoint)
    print_result(resumed)


if __name__ == "__main__":
    main()
