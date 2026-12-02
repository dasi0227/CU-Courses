## Best Practices for Human-AI Collaboration

In my view, the most effective way to collaborate with AI is to divide the workflow into two distinct phases: the **Brainstorm Phase** and the **Specification Phase**.

#### 1. The Brainstorm Phase

In the first phase, the human serves as the **auditor** while the AI acts as the **proposer**. The human is responsible for reviewing and evaluating the AI’s proposed designs, technical roadmaps, and architectural structures. During this phase, the AI should be strictly prohibited from writing any actual project code or deliverables. Instead, its proposals should focus on clarity—going beyond plain text to leverage visual mediums such as interactive HTML prototypes, diagrams, or images. The primary goal is to ensure the human achieves complete understanding before making informed decisions.

This phase is essential because AI tends to **over-engineer**. Drawing on cutting-edge patterns and ideas from countless expert sources, AI often produces overly complex, excessively defensive code. While sophisticated, such solutions are rarely appropriate for every task and can quickly become obscure and impossible to review. Allowing this to happen is equivalent to letting a black box (the AI) build yet another black box (the product). Therefore, as the auditor, the human must actively question, critique, debate, and reject proposals. This phase lays the foundation for everything that follows. Without it, the final product will either be fragile or require a complete refact at a massive sunk cost.

#### 2. The Specification Phase

Once the direction is locked in, the collaboration shifts to execution. Here, the human takes on the role of **product manager** defining clear, meaningful requirements, while the AI acts as the **full-stack developer**, faithfully executing instructions.

A strict red line must be maintained in this phase: the AI must adhere rigorously to the blueprint agreed upon in the previous phase and operate strictly within the boundaries specified by the human, **without unrequested extensions, extrapolations, or even optimazation**. The danger is not necessarily that such additions will immediately break the system or are not good enough, but that an unconstrained AI will introduce unapproved logic and abstractions. As the project grows and approaches context limits, the AI is likely to generate inconsistent code. Worse still, because these unilateral decisions were never communicated, future requirements from the human may clash with the AI’s hidden assumptions, eventually turning the entire system into an entangled, unmaintainable mess.

#### Co-Evolution

Admittedly, earlier workflows like "spec mode, "plan mode" or "goal mode" were created to reinforce AI reliability, and rapid advancements in model capabilities have made some of those older patterns feel less necessary. However, the rise of concepts like `SKILL.md` and `AGENTS.md` proves a fundamental truth: **AI still performs best under well-defined rules and constraints**.

Crafting effective rules and boundaries, in turn, demands solid domain expertise and practical experience from the human. To keep pace with the rapid evolution of AI and maximize collaborative productivity, humans must continuously deepen and broaden their own knowledge. Fortunately, "Chatbot AI" itself can accelerate this learning process, which then empowers humans to better guide and constrain "Agent AI". This process forms **a mutually reinforcing, virtuous cycle**. Real progress happens when humans and AI grow together, rather than when AI advances alone while humans grow complacent and overly dependent.

#### TL;DR

Ultimately, the best paradigm for human-AI collaboration comes down to **alignment**: humans should guide AI to generate outputs that match their own level of understanding and expertise. Only when capabilities are aligned can the final product deliver lasting value, and only then can **the entire process transform from an opaque black box into a transparent white box**.