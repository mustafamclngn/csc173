# Ask, Verify, Teach: Deep RL
Pair number: 1 · Partner 1: Muhammad Mustafa M. Macalangan, 2023-0971, Claude · Partner 2: Bryan Miguel C. Agan, 2023-0022, Gemini

## Warm-up (each partner, before comparing)
Partner 1:
- W1. The RL agent gets rewards instead.
- W2. 4
- W3. Taking a much safer route but longer is much better than risking taking the shorter path but has a 10% chance to slop.
  
Partner 2:
- W1. In reinforcement learning, the agent gets rewards based on the answer that it gives. 
- W2. γ ≈ 4 
- W3. I would rather take a longer path through the middle if it ensures stability that I would reach my destination. 

## Station A (Partner 1)
Explore: 
- A1. In slide 5, the robot first reached the trophy at episode 8. It reached the trophy in 10 of the last 10 episodes after 29 episodes (the last failure was episode 19). In episode 29 the route took 22 steps, because exploration was still at ε = 0.06 so a few moves were random. With *Show what it has learned* ticked, the learned path is 16 steps, which matches the shortest path of 16 shown on the chart.

- A2. In slide 6, the episode ended at T = 5. The trajectory is S₀, A₀, R₁, S₁, A₁, R₂, S₂, A₂, R₃, S₃, A₃, R₄, S₄, A₄, R₅, S₅. On the last step the environment returned R₅ = +10 and S₅, which ended the episode. Total reward = 16, which matches the rewards 0, +1, +5, 0, +10 from the Ask prompt (0 + 1 + 5 + 0 + 10 = 16).

- A3. In slide 8, the agent switches from *Feast later* to *Snack now* at γ ≈ 0.836 (where 2 = 10·γ⁹). At γ = 0.9: G(snack) = 2 × γ⁰ = 2.00 and G(feast) = 10 × γ⁹ = 10 × 0.387 = 3.87, so the agent prefers Feast later (far-sighted). At γ = 0.8: G(snack) = 2.00 and G(feast) = 10 × 0.134 = 1.34, so the agent prefers Snack now (short-sighted).

Verify: 
- Prompt 1 (Markov property & γ): ✅ Matches Slide 7 - the next state depends only on the current state and action; γ works like "money now is worth more than money later," which matches Slide 8.

- Prompt 2 (G₀ with γ = 0.9): ✅ Checked with calculator - 0 + 0.9 + 4.05 + 0 + 6.561 = 11.511.

- Prompt 3 (Why Rₜ₊₁ not Rₜ): ✅ Matches Slide 6 - the reward comes after the action Aₜ, together with the next state Sₜ₊₁.

Summary (3 bullets): 
- Reinforcement learning is mostly trial and error. On slide 5 my results changed every run: in one try the robot first reached the trophy at episode 10, in another at episode 7 or even earlier. But in every run it kept improving until it reached the trophy every time.
- On slide 6, every step follows the same pattern: state → action → reward + next state. The agent and the environment take turns, one after the other, until the episode ends.
- The return G adds up the future rewards, and γ decides how much the future counts. On slide 8, the agent waits for the +10 feast at γ = 0.9 because 3.87 > 2.00, but at γ = 0.8 it takes the +2 snack because 2.00 > 1.34.
  
Quiz question for Partner 2 (answer at the bottom of this file): 
- On slide 8, at roughly what γ does the agent switch from *Feast later* to *Snack now*?

## Station B (Partner 2)
Explore: 
- B1. In slide 11, with deterministic policy, after sampling 100 actions, all the actions were composed of movements to the right direction. There are a total of 100 actions to the right. With stochastic policy, after samping 200 actions (sampling 100 twice), 68% of the actions were composed of movements to the right direction and 32% of the actions were composed of movements upwards. There are a total of 136 actions to the right and 64 actions upwards.

- B2. After setting π(Right∣s₅) to 0.5, then to 1.0, the arrows on the grid either thinned or thickend depending on the value of the slider. When the slider was set to 0.5, the right arrow and the up arrow had the same thickness. When the slider was set to 1.0, the right arrow became thick, while the up arrow gradually became thin until it disappeard in the grid.  

- B3. In the maze picture, the value of the cell right next to the trophy is -1. The value of the cell where the agent starts is -7. A value of -8 means that the destination is not ideal so the agent is penalized.

Verify: 
- Prompt 1 (V vs. Q): ✅ Matches Slide 12 - π(s) evaluates a state overall while Qπ(s,a) evaluates a specific state-action pair, allowing action selection without transition probabilities.
  
- Prompt 2 (Sampling 100 actions): ✅ Matches Slide 10 - Gemini stated that the agent is expected to choose Right an average of 70 times and that the policy is probabilistic, which means the exact count will randomly vary. This matches what's implied on the slide.
  
- Prompt 3 (Deterministic vs. Stochastic Policy): ✅ Matches Slide 10 and 11 - deterministic policies map a state to one fixed action π(s)=a, while stochastic policies output a probability distribution π(a | s).

Summary (3 bullets): 
- A policy is a strategy of the agent on how it maps its actions based from observed and current states. The policy can either be deterministic (fixed) or stochastic (probabilistic).
- Value functions are prediction of future reward. The state-value function tells the agent on how a good a state is, while the action-value function tells the agent how good the state-action pair is.
- A model is the agent's internal representation of how the environment works. It predicts the next state and immediate reward so the agent can plan ahead, whereas model-free agents learn without one.
  
Quiz question for Partner 1 (answer at the bottom of this file): 
- If a stochastic policy is set to π(Right | s_5) = 0.0 and π(Left | s_5) = 1.0, isn't it functionally just a deterministic policy? Explain in one sentence.

## Station C (Partner 1)
Explore: 
- C1. In slide 16, with the agent on s₈ and Right tried 100 times, 93 went as intended to s₉ and 7 slipped (5 to s₅, 2 to s₇), for an average reward of 9.30. With the agent on s₃ and Right tried 100 times, 91 hit the wall and stayed and 9 slipped (3 to s₂, 6 to s₆), for an average reward of -0.91. It is negative because Right from s₃ runs into the edge, which gives -1 most of the time. The demo's own breakdown (90% intended, 5% to each real neighbouring square) shows that the slip only goes to actual squares, never into the wall.

- C2. In slide 18, the four action values for s₈ are Right = 9.00, Up = 0.50, Left = 0.50 and Down = -0.57, so Right is the best. For Down, the slide splits the slip as 0.033 to each of s₅, s₇ and s₉: 0.9 × (-1) + 0.033 × 10 ≈ -0.57.

- C3. In slide 19, with γ = 0.9 and slip 10%, value iteration converged after 15 sweeps: V(s₁) = 6.96, V(s₅) = 8.68, V(s₈) = 9.78, and the arrow in s₃ pointed Down (V(s₃) = 8.62). With *s₆ is a cliff* ticked, it converged after 17 sweeps: V(s₃) = 4.67 and the arrow in s₃ points Left. Q(s₃): Right 2.694, Up 2.694, Left 4.666, Down -8.370. The arrows in s₁, s₂, s₄ and s₅ also switched to Down, so the whole route goes through the middle and bottom row, away from the cliff.

Verify: 
- Prompt 1 (Q(s₈, a) with all V = 0): ✅ Matches Slide 18 - Right 9.0, Up 0.5, Left 0.5, Down -0.57, when the slip is shared among the real neighbouring squares (Slide 16 shows 5% to s₅ and 5% to s₇).

- Prompt 2 (Cliff changes s₃ from Down to Left): ✅ Matches Slide 19 - with the cliff on, the arrow in s₃ points Left and Q(s₃, Down) = -8.370.

- Prompt 3 (Why s₉'s future value is 0): ✅ Matches Slide 18 - s₉ is terminal, so the slide computes 0.9 × (10 + 0.9 × 0.0) = 9.0.

Summary (3 bullets): 
- The chosen moves don't always go the way you want or plan. On slide 16, pressing Right from s₈ reached s₉ only 93 times out of 100. From s₃, Right hit the wall 91 times and averaged -0.91. Because of this, the agent has to judge each action by its expected result, not by the result it hopes for.
- The Bellman equation turns the uncertainty into one number for each action you can take. Each possible outcome is weighted by its probability, and the agent picks the action with the highest Q.
- Value iteration repeats that update until the values stop changing, and the arrows then show the best policy. On slide 19 it converged after about 15 sweeps. Turning s₆ into a cliff changed the best action in s₃ from Down to Left, because Q(s₃, Down) dropped to -8.37. The agent now takes a longer route that avoids the 10% risk of slipping into the cliff.
  
Quiz question for Partner 2 (answer at the bottom of this file): 
- On slide 19 with *s₆ is a cliff* ticked, which way does the arrow in s₃ point?

## Station D (Partner 2)
Explore: 
- D1. The greedy policy is s₁ → Left, s₂ → Right, s₃ → tie (either), s₄ → Left. s₃ is a tie as both actions have the same future rewards, with it being 0.0.
- D2. 100 x 100 is 10,000 states, and when multiplied by 4 states, it results to a total of 40,000 Q-values. For the screen pixels, when setting it to 84 x 84, the total possible states is 256^7056 possible states, which is equal to 10^16992 states. That amount is already more than the atoms in the observable universe.
- D3. The value network (critic) outputs a single number, and the policy network (actor) outputs a probablity for each action.
- D4. For the actor critic, the algorithms that are highlighted are the PPO, DDPG, SAC algorithms.

Verify: 
- Prompt 1 (DQN & REINFORCE): ✅ Matches Slides 26 and 27 - DQN requires discrete actions for argmax and uses experience replay and target networks to stabilize training, while REINFORCE suffers from high variance because it relies on full episodic returns.

- Prompt 2 (84×84 Grayscale States): ✅ Matches Slide 23 - 84 × 84 equals 7,056 pixels, and 256^7,056 converts to approximately 10^16,993 possible states, matching the state explosion shown in the demo.

- Prompt 3 (Self-Driving Car Algorithm): ✅ Matches Slide 27 - DDPG is listed under continuous control use cases including vehicle trajectory following, making it suited for smooth steering and speed adjustments.

Summary (3 bullets): 
- Traditional Reinforcement Learning stores value for every state or state-action pair in a table. For large states or actions, the complexity grows exponentially.
- In contrast, Deep Reinforcement Learning uses Deep Neural Networks to handle complex, high-dimensional outputs in order to handle large states or actions.
- A policy network is the "actor" that chooses and performs actions in the environment while the value network is the "critic" that evaluates the actor's performance.
  
Quiz question for Partner 1 (answer at the bottom of this file): 
- True or False: Deep Reinforcement Learning is not preferred when the state space is huge or high-dimensional (such as raw images or multi-sensor inputs).

## Teach-backs
- Station A (Teacher: Partner 1 | Listener: Partner 2):
  - Claim checked: The agent and environment follows the same patterns in a loop: state -> action -> reward + next state (Slide [6]) - ✅ - Initials: BMCA
  - Quiz answer: The answer is γ ≈ 0.836 - Right
  
- Station B (Teacher: Partner 2 | Listener: Partner 1):
  - Claim checked: For this stochastic policy, the probability is set to 50% for both the right and up directions. Every action have a 50% chance of the agent going either right or upwards. (Slide [9]) - ✅ - Initials: MMMM
  - Quiz answer: Yes, a stochastic policy with all of its probability it can only ever take one action, same with deterministic policy. - Right
  
- Station C (Teacher: Partner 1 | Listener: Partner 2):
  - Claim checked: The uncertainty gets turned into one number per action you take with Bellman's equation. Each possible outcome is weighted by its probability, and the agent picks the action with the highest Q. (Slide [18]) - ✅ - Initials: BMCA
  - Quiz answer: The arrow in s₃ points to the left when s₆ is a cliff is ticked. - Right
  
- Station D (Teacher: Partner 2 | Listener: Partner 1):
  - Claim checked: Traditional RL's complexity grows exponentially as the number of possible states or actions increases; a screen of 84 x 84 grey pixels has 10^16992 possible states, more than the atoms in the observable universe (Slide [23]) - ✅ - Initials: MMMM
  - Quiz answer: False, because Deep RL is used when the state space is huge, since that is where it is preferable. - Right

## Catch the AI
- Prompt: In a 3×3 Grid World (states s1 to s9 in rows: s1 s2 s3 / s4 s5 s6 / s7 s8 s9), s9 is the goal (+10 reward), bumping into an outer wall gives -1 and stays in place, all other moves give 0, and γ = 0.9. There is a 10% slip probability. Assuming all state values V(s) are currently 0, compute Q(s8, Down). Give only the final number.
- What the AI said: -0.40
- Why it's wrong (slide and numbers): Wrong on Slide 18. Standard RL assumes 5% perpendicular slip (0.9(-1) + 0.05(0) + 0.05(10) = -0.40), whereas Slide 18's demo splits the 10% slip equally among all 3 open neighboring cells (0.033 each to s5, s7, and s9): 0.9(-1 + 0.9×0) + 0.033(0 + 0.9×0) + 0.033(0 + 0.9×0) + 0.033(10 + 0.9×0) = -0.57.

## Exit ticket (each partner alone, no AI)
Partner 1: 
- E1. Agent, Environment, State, Action, and Reward. Rewards is the agent's learning signal
- E2. Less than +8, 10 x 0.9^3 = 10 x 0.729 = 7.29 < 8
- E3. This is because the agent avoid slipping of the edge.
- E4. Because it does not fit since a Q-table has way much possible states that the Atari can handle.

Partner 2: 
- E1: The four things in the loop are the Agent, Environment, State, Action, and Reward, and Reward is the agent's only learning signal.
- E2: It is worth less than +8 right now as 10 x 0.9^3 = 10 x 0.729 = 7.29 < 8.
- E3: Because there is a chance of slipping off the edge and getting a huge negative penalty (-100), the safer longer path gives a higher expected cumulative reward than risking the cliff.
- E4: An 84 x 84 pixel screen has way too many possible states (~ 10^16,993) to fit in memory or ever visit in a table, so we replace the Q-table with a deep neural network that approximates Q-values and generalizes across similar screens.
  
## Quiz answers
- Station A: γ ≈ 0.836. On slide 8, the switch happens where 2 = 10·γ⁹. Below it the agent takes the snack, and above it the agent waits for the feast.
- Station B: Yes - putting 100% probability (1.0) on a single action means the agent will always choose Left in state s_5 with zero randomness, making it behave identically to a deterministic policy π(Left | s_5).
- Station C: Left. On slide 19 with the cliff on, Q(s₃, Left) = 4.666 is the highest, while Q(s₃, Down) = -8.370.
- Station D: False (Slides 22–23) — Traditional Q-tables become impossible to store when state spaces are huge or high-dimensional (like 84 x 84 pixel screens), which is the exact reason Deep RL uses neural networks to approximate values instead.