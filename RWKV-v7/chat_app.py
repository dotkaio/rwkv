#!/usr/bin/env python3
########################################################################################################
# RWKV-7 Chat App - Simple Terminal UI
# Run with: python chat_app.py
########################################################################################################

import copy
import torch
import types
from torch.nn import functional as F
import torch.nn as nn
from typing import List
import sys
import os
import json
from datetime import datetime

torch._C._jit_set_autocast_mode(False) # type: ignore

MyModule = torch.jit.ScriptModule
MyFunction = torch.jit.script_method # type: ignore
MyStatic = torch.jit.script

########################################################################################################
# CONFIG
########################################################################################################

args = types.SimpleNamespace()
args.MODEL_NAME = "RWKV-x070-World-2.9B-v3-20250211-ctx4096"
args.n_layer = 32
args.n_embd = 2560
args.vocab_size = 65536
args.head_size = 64

DTYPE = torch.float32  # CPU mode

# Generation settings (can be changed at runtime)
SETTINGS = {
    'temperature': 1.0,
    'top_p': 0.8,
    'max_tokens': 300
}

# Memory settings
MEMORY_DIR = "chat_memories"
MEMORY_STATE_FILE = os.path.join(MEMORY_DIR, "state.pt")
MEMORY_HISTORY_FILE = os.path.join(MEMORY_DIR, "history.json")

# Global persistent state (will be initialized after model loads)
current_state = None
conversation_history = []
message_count = 0

########################################################################################################
# TOKENIZER
########################################################################################################

class RWKV_TOKENIZER():
    table: list[list[list[bytes]]]
    good: list[set[int]]
    wlen: list[int]

    def __init__(self, file_name):
        self.idx2token = {}
        sorted_tokens = []
        lines = open(file_name, "r", encoding="utf-8").readlines()
        for l in lines:
            idx = int(l[:l.index(' ')])
            x = eval(l[l.index(' '):l.rindex(' ')])
            x = x.encode("utf-8") if isinstance(x, str) else x
            assert isinstance(x, bytes)
            assert len(x) == int(l[l.rindex(' '):])
            sorted_tokens += [x]
            self.idx2token[idx] = x

        self.token2idx = {}
        for k, v in self.idx2token.items():
            self.token2idx[v] = int(k)

        self.table = [[[] for j in range(256)] for i in range(256)]
        self.good = [set() for i in range(256)]
        self.wlen = [0 for i in range(256)]

        for i in reversed(range(len(sorted_tokens))):
            s = sorted_tokens[i]
            if len(s) >= 2:
                s0 = int(s[0])
                s1 = int(s[1])
                self.table[s0][s1] += [s]
                self.wlen[s0] = max(self.wlen[s0], len(s))
                self.good[s0].add(s1)

    def encodeBytes(self, src: bytes) -> list[int]:
        src_len: int = len(src)
        tokens: list[int] = []
        i: int = 0
        while i < src_len:
            s: bytes = src[i: i + 1]
            if i < src_len - 1:
                s1: int = int(src[i + 1])
                s0: int = int(src[i])
                if s1 in self.good[s0]:
                    sss: bytes = src[i: i + self.wlen[s0]]
                    try:
                        s = next(filter(sss.startswith, self.table[s0][s1]))
                    except:
                        pass
            tokens.append(self.token2idx[s])
            i += len(s)
        return tokens

    def decodeBytes(self, tokens):
        return b''.join(map(lambda i: self.idx2token[i], tokens))

    def encode(self, src: str):
        return self.encodeBytes(src.encode("utf-8"))

    def decode(self, tokens):
        return self.decodeBytes(tokens).decode('utf-8')

########################################################################################################
# MODEL
########################################################################################################

class RWKV_RNN(MyModule):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.n_embd = args.n_embd
        self.n_layer = args.n_layer
        self.eval()

        self.z = torch.load(args.MODEL_NAME + '.pth', map_location='cpu')
        z = self.z
        self.n_head, self.head_size = z['blocks.0.att.r_k'].shape

        keys = list(z.keys())
        for k in keys:
            if k.endswith('att.w0'):
                z[k] = z[k].float()
            else:
                z[k] = z[k].to(dtype=DTYPE)
            z[k] = z[k].squeeze()
            if k.endswith('att.r_k'):
                z[k] = z[k].flatten()
        assert self.head_size == args.head_size

        z['emb.weight'] = F.layer_norm(
            z['emb.weight'], (args.n_embd,), weight=z['blocks.0.ln0.weight'], bias=z['blocks.0.ln0.bias'])
        z['blocks.0.att.v0'] = z['blocks.0.att.a0']
        z['blocks.0.att.v1'] = z['blocks.0.att.a1']
        z['blocks.0.att.v2'] = z['blocks.0.att.a2']

    @MyFunction
    def forward(self, token: int, state: List[torch.Tensor]):
        with torch.no_grad():
            z = self.z
            x = z['emb.weight'][token]

            v_first = torch.empty_like(x)
            for i in range(self.n_layer):
                bbb = f'blocks.{i}.'
                att = f'blocks.{i}.att.'
                ffn = f'blocks.{i}.ffn.'

                xx = F.layer_norm(x, (self.n_embd,), weight=z[bbb+'ln1.weight'], bias=z[bbb+'ln1.bias'])
                xx, state[i*3+0], state[i*3+1], v_first = time_mixing(i, self.n_head, self.head_size, xx, state[i*3+0], v_first, state[i*3+1],
                    z[att+'x_r'], z[att+'x_w'], z[att+'x_k'], z[att+'x_v'], z[att+'x_a'], z[att+'x_g'],
                    z[att+'w0'], z[att+'w1'], z[att+'w2'], z[att+'a0'], z[att+'a1'], z[att+'a2'], z[att+'v0'], z[att+'v1'], z[att+'v2'],
                    z[att+'g1'], z[att+'g2'], z[att+'k_k'], z[att+'k_a'], z[att+'r_k'],
                    z[att+'key.weight'], z[att+'value.weight'], z[att+'receptance.weight'], z[att+'output.weight'],
                    z[att+'ln_x.weight'], z[att+'ln_x.bias'])
                x = x + xx

                xx = F.layer_norm(x, (self.n_embd,), weight=z[bbb+'ln2.weight'], bias=z[bbb+'ln2.bias'])
                xx, state[i*3+2] = channel_mixing(xx, state[i*3+2], z[ffn+'x_k'], z[ffn+'key.weight'], z[ffn+'value.weight'])
                x = x + xx

            x = F.layer_norm(x, (self.n_embd,), weight=z['ln_out.weight'], bias=z['ln_out.bias'])
            x = z['head.weight'] @ x
            return x, state

########################################################################################################
# KERNELS
########################################################################################################

def time_mixing__(layer_id: int, H: int, N: int, x, x_prev, v_first, state, x_r, x_w, x_k, x_v, x_a, x_g, w0, w1, w2, a0, a1, a2, v0, v1, v2, g1, g2, k_k, k_a, r_k, kw, vw, rw, ow, ln_w, ln_b):
    xx = x_prev - x
    xr, xw, xk, xv, xa, xg = x+xx*x_r, x+xx*x_w, x+xx*x_k, x+xx*x_v, x+xx*x_a, x+xx*x_g

    r = rw @ xr
    w = torch.tanh(xw @ w1) @ w2
    k = kw @ xk
    v = vw @ xv
    a = torch.sigmoid(a0 + (xa @ a1) @ a2)
    g = torch.sigmoid(xg @ g1) @ g2

    kk = k * k_k
    kk = torch.nn.functional.normalize(kk.view(H, N), dim=-1, p=2.0).view(-1)
    k = k * (1 + (a-1) * k_a)

    if layer_id == 0:
        v_first = v
    else:
        v = v + (v_first - v) * torch.sigmoid(v0 + (xv @ v1) @ v2)

    w = w0 + w.float()
    assert w.dtype == torch.float
    w = torch.exp(-0.606531 * torch.sigmoid(w))

    vk = v.view(H, N, 1) @ k.view(H, 1, N)
    ab = (-kk).view(H, N, 1) @ (kk*a).view(H, 1, N)
    state = state * w.view(H, 1, N) + state @ ab.float() + vk.float()
    out = state.to(dtype=x.dtype) @ r.view(H, N, 1)

    out = torch.nn.functional.group_norm(out.view(1, H*N), num_groups=H, weight=ln_w, bias=ln_b, eps=64e-5).view(H*N)
    out = out + ((r * k * r_k).view(H, N).sum(dim=-1, keepdim=True) * v.view(H, N)).view(H*N)
    return ow @ (out * g), x, state, v_first

try:
    time_mixing = torch.compile(time_mixing__, mode="max-autotune", fullgraph=True, dynamic=False)
except:
    time_mixing = torch.jit.script(time_mixing__)

def channel_mixing__(x, x_prev, x_k, kw, vw):
    xx = x_prev - x
    k = x + xx * x_k
    k = torch.relu(kw @ k) ** 2
    return vw @ k, x

try:
    channel_mixing = torch.compile(channel_mixing__, mode="max-autotune", fullgraph=True, dynamic=False)
except:
    channel_mixing = torch.jit.script(channel_mixing__)

########################################################################################################
# SAMPLING
########################################################################################################

@MyStatic
def sample_logits(logits, temperature: float = 1.0, top_p: float = 0.8, top_k: int = 0):
    probs = F.softmax(logits.float(), dim=-1)
    sorted_probs, sorted_ids = torch.sort(probs, descending=True)
    
    if top_k > 0:
        probs[sorted_ids[top_k:]] = 0
    
    if top_p < 1:
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        cutoff_index = torch.searchsorted(cumulative_probs, top_p)
        cutoff = sorted_probs[cutoff_index]
        probs[probs < cutoff] = 0
        if top_p > 0:
            idx = torch.where(probs == cutoff)[0]
            if len(idx) > 0:
                probs[idx] = cutoff + (top_p - torch.sum(probs).item()) / len(idx)
    
    if temperature != 1.0:
        probs = probs ** (1.0 / temperature)
    
    return torch.multinomial(probs, num_samples=1).item()

########################################################################################################
# HELPER FUNCTIONS
########################################################################################################

def create_state():
    state = [None for _ in range(args.n_layer * 3)]
    for i in range(args.n_layer):
        state[i*3+0] = torch.zeros(args.n_embd, dtype=DTYPE, requires_grad=False, device="cpu") # type: ignore
        state[i*3+1] = torch.zeros((args.n_embd // args.head_size, args.head_size, args.head_size), dtype=torch.float, requires_grad=False, device="cpu") # type: ignore
        state[i*3+2] = torch.zeros(args.n_embd, dtype=DTYPE, requires_grad=False, device="cpu") # type: ignore
    return state

########################################################################################################
# MEMORY MANAGEMENT
########################################################################################################

def ensure_memory_dir():
    """Create memory directory if it doesn't exist"""
    if not os.path.exists(MEMORY_DIR):
        os.makedirs(MEMORY_DIR)

def save_memory():
    """Save current state and conversation history to disk"""
    global current_state, conversation_history
    ensure_memory_dir()
    
    try:
        # Save model state
        if current_state is not None:
            torch.save(current_state, MEMORY_STATE_FILE)
        
        # Save conversation history
        history_data = {
            'history': conversation_history,
            'last_saved': datetime.now().isoformat(),
            'message_count': len(conversation_history)
        }
        with open(MEMORY_HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(history_data, f, indent=2, ensure_ascii=False)
        
        return True
    except Exception as e:
        print(f"\n❌ Failed to save memory: {e}")
        return False

def load_memory():
    """Load saved state and conversation history from disk"""
    global current_state, conversation_history
    
    state_exists = os.path.exists(MEMORY_STATE_FILE)
    history_exists = os.path.exists(MEMORY_HISTORY_FILE)
    
    if not state_exists and not history_exists:
        return False
    
    try:
        # Load model state
        if state_exists:
            current_state = torch.load(MEMORY_STATE_FILE, map_location='cpu')
        
        # Load conversation history
        if history_exists:
            with open(MEMORY_HISTORY_FILE, 'r', encoding='utf-8') as f:
                history_data = json.load(f)
                conversation_history = history_data.get('history', [])
                last_saved = history_data.get('last_saved', 'unknown')
                print(f"📚 Loaded {len(conversation_history)} messages from memory")
                print(f"   Last saved: {last_saved}")
        
        return True
    except Exception as e:
        print(f"\n⚠️ Could not load memory: {e}")
        return False

def clear_memory():
    """Clear all saved memory"""
    global current_state, conversation_history
    
    current_state = create_state()
    conversation_history = []
    
    # Delete files
    if os.path.exists(MEMORY_STATE_FILE):
        os.remove(MEMORY_STATE_FILE)
    if os.path.exists(MEMORY_HISTORY_FILE):
        os.remove(MEMORY_HISTORY_FILE)
    
    print("🧹 Memory cleared!")

def show_history(n=10):
    """Show recent conversation history"""
    if not conversation_history:
        print("📭 No conversation history yet.")
        return
    
    print(f"\n📜 Last {min(n, len(conversation_history))} messages:")
    print("-" * 50)
    for msg in conversation_history[-n:]:
        role = msg.get('role', 'unknown')
        content = msg.get('content', '')[:100]
        if len(msg.get('content', '')) > 100:
            content += "..."
        emoji = "👤" if role == 'user' else "🪿"
        print(f"{emoji} {role.capitalize()}: {content}")
    print("-" * 50)
    print(f"Total messages: {len(conversation_history)}")

########################################################################################################
# RESPONSE GENERATION
########################################################################################################

def generate_response(message):
    """Generate a response to a user message with streaming output and persistent memory"""
    global current_state, conversation_history, message_count
    
    # Initialize state if needed
    if current_state is None:
        current_state = create_state()
    
    # Build the prompt for this turn only
    prompt = "User: " + message + "\n\nAssistant:"
    
    # Encode and process the new prompt through current state
    tokens = tokenizer.encode(prompt)
    out = None
    for token in tokens:
        out, current_state = model.forward(token, current_state) # type: ignore
    
    # Generate response
    all_tokens = []
    prev_text = ""
    
    for i in range(SETTINGS['max_tokens']):
        token = sample_logits(out, SETTINGS['temperature'], SETTINGS['top_p'])
        
        # Stop on end tokens
        if token == 0 or token == 1:
            break
            
        all_tokens.append(token)
        
        # Process token through state to maintain context
        out, current_state = model.forward(token, current_state) # type: ignore
        
        try:
            decoded = tokenizer.decode(all_tokens)
            if '\ufffd' not in decoded:
                # Print only new characters (streaming effect)
                new_chars = decoded[len(prev_text):]
                print(new_chars, end="", flush=True)
                prev_text = decoded
                
                # Stop if we see "User:" (new turn)
                if "User:" in decoded:
                    break
        except:
            pass
    
    print()  # New line after response
    
    # Clean up response
    response = prev_text
    if "User:" in response:
        response = response.split("User:")[0].strip()
    
    # Save to conversation history
    conversation_history.append({'role': 'user', 'content': message, 'timestamp': datetime.now().isoformat()})
    conversation_history.append({'role': 'assistant', 'content': response, 'timestamp': datetime.now().isoformat()})
    
    # Auto-save every 5 messages
    message_count += 1
    if message_count % 5 == 0:
        save_memory()
    
    return response

########################################################################################################
# MAIN
########################################################################################################

def print_banner():
    print("\n" + "="*60)
    print("🪿  RWKV-7 'Goose' Chat - 2.9B Model")
    print("="*60)
    print("Running locally on CPU | Type 'quit' to exit")
    print("Type 'help' for commands")
    print("="*60 + "\n")

def print_help():
    print("""
╔════════════════════════════════════════════════════════════╗
║                      COMMANDS                              ║
╠════════════════════════════════════════════════════════════╣
║  GENERAL                                                   ║
║  quit, exit, q  - Save memory and exit                     ║
║  help, h, ?     - Show this help                           ║
║  clear, c       - Clear screen                             ║
╠════════════════════════════════════════════════════════════╣
║  MEMORY                                                    ║
║  save           - Save conversation to disk                ║
║  forget         - Clear all memory (start fresh)           ║
║  history        - Show recent conversation                 ║
╠════════════════════════════════════════════════════════════╣
║  SETTINGS                                                  ║
║  temp <value>   - Set temperature (0.1-2.0)                ║
║  topp <value>   - Set top-p (0.1-1.0)                      ║
║  tokens <value> - Set max tokens (50-1000)                 ║
╠════════════════════════════════════════════════════════════╣
║  Current: temp={:.1f}, top_p={:.1f}, max_tokens={}         
║  Memory: {} messages saved                                 
╚════════════════════════════════════════════════════════════╝
""".format(SETTINGS['temperature'], SETTINGS['top_p'], SETTINGS['max_tokens'], len(conversation_history)))

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 Loading RWKV-7 2.9B model...")
    print("⏳ This may take 1-2 minutes on first run...")
    print("="*60 + "\n")
    
    tokenizer = RWKV_TOKENIZER("rwkv_vocab_v20230424.txt")
    model = RWKV_RNN(args)
    
    print("\n✅ Model loaded successfully!")
    
    # Try to load previous memory
    print("\n🧠 Checking for saved memory...")
    if load_memory():
        print("✅ Previous conversation restored!")
    else:
        print("📝 Starting fresh conversation.")
        current_state = create_state()
    
    print_banner()
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            lower_input = user_input.lower()
            
            if lower_input in ['quit', 'exit', 'q']:
                print("\n💾 Saving memory...")
                if save_memory():
                    print("✅ Memory saved!")
                print("👋 Goodbye!")
                break
            elif lower_input in ['help', 'h', '?']:
                print_help()
                continue
            elif lower_input in ['clear', 'c']:
                print("\033[H\033[J")  # Clear screen
                print_banner()
                continue
            elif lower_input == 'save':
                if save_memory():
                    print("✅ Memory saved successfully!")
                continue
            elif lower_input == 'forget':
                confirm = input("⚠️ This will erase all memory. Are you sure? (yes/no): ")
                if confirm.lower() == 'yes':
                    clear_memory()
                else:
                    print("Cancelled.")
                continue
            elif lower_input == 'history':
                show_history()
                continue
            elif lower_input.startswith('temp '):
                try:
                    SETTINGS['temperature'] = max(0.1, min(2.0, float(lower_input.split()[1])))
                    print(f"✓ Temperature set to {SETTINGS['temperature']}")
                except:
                    print("❌ Invalid. Use: temp 0.8")
                continue
            elif lower_input.startswith('topp '):
                try:
                    SETTINGS['top_p'] = max(0.1, min(1.0, float(lower_input.split()[1])))
                    print(f"✓ Top-P set to {SETTINGS['top_p']}")
                except:
                    print("❌ Invalid. Use: topp 0.8")
                continue
            elif lower_input.startswith('tokens '):
                try:
                    SETTINGS['max_tokens'] = max(50, min(1000, int(lower_input.split()[1])))
                    print(f"✓ Max tokens set to {SETTINGS['max_tokens']}")
                except:
                    print("❌ Invalid. Use: tokens 300")
                continue
            
            # Generate response
            print("\n🪿 Assistant: ", end="", flush=True)
            generate_response(user_input)
            print()
            
        except KeyboardInterrupt:
            print("\n\n💾 Saving memory before exit...")
            save_memory()
            print("👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            continue
