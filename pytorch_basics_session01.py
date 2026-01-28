

import torch
import numpy as np

def clear_screen():
    print("\n" * 2)

def wait():
    input("\n>>> Press Enter ...")
    clear_screen()

def show_code(code_string):
    print("    " + code_string.replace("\n", "\n    "))


print("""

Session 01 : Introduction to LLMs 
@author : Meisam Taheri 
Date : 27/01/2025

""")
wait()
# Start the tutorial
clear_screen()
print("=" * 60)
print("   PYTORCH TENSOR BASICS")
print("=" * 60)

print("If you havent installed requiremnts.txt yet, go ahead and install it ")
print("""
   first we need to create an virtual envirnoment in vs code first create a new project folder \n
      in that project folder we can create a venv by this command \n
      >> python3 -m venv venv
      Note !!! : we must  use venv  \n

      We use venv in Python to create isolated project environments, \n 
      which prevents conflicts between different projects that may require different versions of the same package.\n
      It is considered a best practice for any serious Python development. \n
      then use the following command in terminal to activate the venv :\n
      >> source venv/bin/activate

""")
print("pip install -r requirements.txt")
print(""" now these packages should be fine and working
import torch
import numpy as np
------
if your pytorch gets any errors you can follow the link below and install it manually :
      https://pytorch.org/

      

""")

wait()

print("""

I'll explain each concept, then show you the code and its output.
      
By the end of this lesson, you'll understand:
  - What tensors are and why we need them
  - How to create tensors in different ways
  - The three key properties: shape, dtype, and device
  - How tensors are used in language models

""")
wait()

print("""
!!! before we start coding we can check if Cuda is detected and pytorch is working " \n
      I can do that using this code \n
      
def check_pytorch():
    #Check if PyTorch is installed and working.
    print("\nChecking PyTorch...")
    try:
        import torch
        print(f"  PyTorch version: {torch.__version__}")
        print("   PyTorch imported successfully")
        return True
    except ImportError as e:
        print(f"   PyTorch not found: {e}")
        print("  Install with: pip install torch")
        return False


def check_cuda():
    #Check CUDA/GPU availability.
    print("\nChecking CUDA/GPU...")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            print(f"  Number of GPUs: {torch.cuda.device_count()}")
            print("   GPU available and ready")
        else:
            print("   No GPU detected - running on CPU")
            print("  This is perfectly fine for Week 1!")
        return True
    except Exception as e:
        print(f"    CUDA check failed: {e}")
        print("  Continuing with CPU...")
        return True  # Not a critical failure
""")


wait()
# ============================================================================
# Pytoch and Cuda test code 
# ============================================================================

def check_pytorch():
    """Check if PyTorch is installed and working."""
    print("\nChecking PyTorch...")
    try:
        import torch
        print(f"  PyTorch version: {torch.__version__}")
        print("   PyTorch imported successfully")
        return True
    except ImportError as e:
        print(f"   PyTorch not found: {e}")
        print("  Install with: pip install torch")
        return False


def check_cuda():
    """Check CUDA/GPU availability."""
    print("\nChecking CUDA/GPU...")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            print(f"  Number of GPUs: {torch.cuda.device_count()}")
            print("   GPU available and ready")
        else:
            print("   No GPU detected - running on CPU")
            print("  This is perfectly fine for Week 1!")
        return True
    except Exception as e:
        print(f"    CUDA check failed: {e}")
        print("  Continuing with CPU...")
        return True  # Not a critical failure


check_pytorch()
check_cuda()

wait()
# ============================================================================
# PART 1: WHAT IS A TENSOR?
# ============================================================================
print("PART 1: What is a Tensor?")
print("-" * 40)
print("")
print("first let me ask you, What is Data ???? ")
print("")
wait()
print("""

Everything a computer works with is data. A photo is data - it's just
a grid of colored pixels. A song is data - it's sound waves stored as
numbers. And text? Also data.

But here's the thing: neural networks can ONLY work with numbers.
They can't understand the word "hello" directly. They need numbers.

So we need a way to organize numbers. Let's look at the options...
""")
wait()


print("ORGANIZING NUMBERS: Level 1 - A Single Number")
print("-" * 40)
print("""
The simplest case: just one number.

Examples from real life:
  - The temperature right now: 72
  - Your age: 25
  - A probability: 0.85

In math, we call this a SCALAR.
In PyTorch, even a single number can be a tensor (a 0-dimensional one).

Let me show you:
""")
wait()

print("Code:")
show_code("scalar = torch.tensor(42)")
print("\nOutput:")
scalar = torch.tensor(42)
print(f"    scalar = {scalar}")
print(f"    Number of dimensions: {scalar.dim()}")
print(f"    The actual value: {scalar.item()}")
print("""
Notice: scalar.dim() returns 0 - it has zero dimensions.
It's just a single number wrapped in a tensor.
""")
wait()


print("ORGANIZING NUMBERS: Level 2 - A List of Numbers")
print("-" * 40)
print("""
What if we have multiple numbers in a row?

Examples from real life:
  - Temperatures for the week: [72, 75, 68, 70, 73, 77, 74]
  - Your exam scores: [85, 92, 78, 95]
  - A sentence as word IDs: [101, 452, 789, 102]

In math, we call this a VECTOR.
In PyTorch, this is a 1-dimensional tensor.

Let me show you:
""")
wait()

print("Code:")
show_code("temperatures = torch.tensor([72, 75, 68, 70, 73])")
print("\nOutput:")
temperatures = torch.tensor([72, 75, 68, 70, 73])
print(f"    temperatures = {temperatures}")
print(f"    Number of dimensions: {temperatures.dim()}")
print(f"    Shape: {temperatures.shape}")
print("""
The shape (5,) tells us there are 5 numbers in a row.
The comma after the 5 indicates it's a tuple with one element,
meaning this is a 1-dimensional structure.
      
      ### Why does this matter? ###
The number of elements in the shape tuple tells you the number of dimensions:

\t Shape        | Dimensions | What it represents
\t -------------|------------|----------------------------
\t (5,)         | 1D         | A row of 5 numbers
\t (3, 5)       | 2D         | 3 rows × 5 columns (a table)
\t (2, 3, 5)    | 3D         | 2 layers of 3×5 tables
      
""")
wait()


print("ORGANIZING NUMBERS: Level 3 - A Table of Numbers")
print("-" * 40)
print("""
What if we need rows AND columns? Like a spreadsheet?

Example - temperatures in different cities over several days:

                Mon  Tue  Wed  Thu  Fri
    New York    72   75   68   70   73
    Los Angeles 85   87   84   86   88
    Chicago     65   63   60   62   67

This is a TABLE - it has 3 rows and 5 columns.
In math, we call this a MATRIX.
In PyTorch, this is a 2-dimensional tensor.

Let me show you:
""")
wait()

print("Code:")
show_code("""temps_table = torch.tensor([
    [72, 75, 68, 70, 73],
    [85, 87, 84, 86, 88],
    [65, 63, 60, 62, 67]
])""")
print("\nOutput:")
temps_table = torch.tensor([
    [72, 75, 68, 70, 73],
    [85, 87, 84, 86, 88],
    [65, 63, 60, 62, 67]
])
print(f"    temps_table = \n    {temps_table}")
print(f"\n    Number of dimensions: {temps_table.dim()}")
print(f"    Shape: {temps_table.shape}")
print("""
The shape (3, 5) means: 3 rows, 5 columns.
We now have TWO dimensions to describe this data.
""")
wait()


# ============================================================================
# ORGANIZING NUMBERS: Level 4 - A Stack of Tables
# ============================================================================


print("ORGANIZING NUMBERS: Level 4 - A Stack of Tables")
print("-" * 40)
print("""
What if we need even MORE structure?

Example: What if we want that temperature table for MULTIPLE WEEKS?

    Week 1: [table of temperatures]
    Week 2: [table of temperatures]
    Week 3: [table of temperatures]

Now we have 3 weeks x 3 cities x 5 days = a 3D structure!

In PyTorch, this is a 3-dimensional tensor.
This is actually very common in deep learning.

Let me show you:
""")
wait()

print("Code:")
show_code("""tensor_3d = torch.tensor([
    [[72, 75, 68], [85, 87, 84]],   # Week 1
    [[70, 73, 71], [86, 88, 85]]    # Week 2
])""")
print("\nOutput:")
tensor_3d = torch.tensor([
    [[72, 75, 68], [85, 87, 84]],
    [[70, 73, 71], [86, 88, 85]]
])
print(f"    tensor_3d = \n    {tensor_3d}")
print(f"\n    Number of dimensions: {tensor_3d.dim()}")
print(f"    Shape: {tensor_3d.shape}")
print("""
The shape (2, 2, 3) means:
  - 2 weeks
  - 2 cities per week
  - 3 days per city

We have THREE dimensions now.
""")
wait()


print("SO WHAT IS A TENSOR?")
print("-" * 40)
print("""
Here's the key insight:

A TENSOR is just a general term for a container of numbers that can
have ANY number of dimensions:

    0 dimensions = scalar (single number)
    1 dimension  = vector (list)
    2 dimensions = matrix (table)
    3 dimensions = cube of numbers
    4 dimensions = stack of cubes
    ... and so on

The word "tensor" covers ALL of these cases.

Don't let the fancy name intimidate you. It's just a list
in Python or a spreadsheet in Excel, you already used tensors before.
tensor is just a term in Pytorch :)
""")
wait()


print("THEN .... WHY NOT JUST USE PYTHON LISTS?")
print("-" * 40)
print("""
Python lists can hold numbers too. So why use tensors?

Three big reasons:

1. SPEED
   Tensors use optimized code written in C. They're MUCH faster
   than Python lists for mathematical operations.

2. GPU SUPPORT
   Tensors can run on graphics cards (GPUs), which can be 100x faster
   for the kind of math neural networks do.

3. AUTOMATIC GRADIENTS
   PyTorch can automatically calculate derivatives for tensors.
   This is essential for training neural networks.
   A derivative (or gradient) tells you how much one value changes when you change another value.
   Neural networks learn by adjusting numbers (called weights) to make better predictions.


Think of it this way: you COULD dig a hole with a spoon, but
a shovel is the right tool for the job. Tensors are our shovel.
""")
wait()


# ============================================================================
# PART 2: UNDERSTANDING SHAPE
# ============================================================================

print("PART 2: Understanding Shape")
print("-" * 40)
print("""
If there's ONE thing you remember from this lesson, let it be this:

    ALWAYS KNOW THE SHAPE OF YOUR TENSORS

I cannot stress this enough. When I help students debug their code,
about 80% of the bugs come from shape mismatches - trying to combine
tensors that don't fit together.

Shape tells you: how many numbers are there, and how are they organized?
""")
wait()


print("READING SHAPES")
print("-" * 40)
print("""
Let's practice reading shapes:

    Shape (5,)       = 5 numbers in a line (1D)
    Shape (3, 4)     = 3 rows, 4 columns (2D)
    Shape (2, 3, 4)  = 2 tables, each with 3 rows and 4 columns (3D)

To find the total number of elements, multiply all dimensions:
    
    (5,)      = 5 elements
    (3, 4)    = 3 x 4 = 12 elements
    (2, 3, 4) = 2 x 3 x 4 = 24 elements

Let me show you how to check shapes in code:
""")
wait()

print("Code:")
show_code("""example = torch.randn(2, 3, 4)  # Random 3D tensor
print(example.shape)
print(example.dim())
print(example.numel())""")
print("\nOutput:")
example = torch.randn(2, 3, 4)
print(f"    Shape: {example.shape}")
print(f"    Number of dimensions: {example.dim()}")
print(f"    Total elements: {example.numel()}")
print("""
.shape gives you the size of each dimension
.dim() tells you how many dimensions
.numel() counts the total number of elements
""")
wait()


print("SHAPES IN LANGUAGE MODELS")
print("-" * 40)
print("""
In this course, you'll see shapes like (32, 128, 768) a lot.

What does that mean?

By convention in language models:
    
    First dimension  = BATCH SIZE (how many sentences at once)
    Second dimension = SEQUENCE LENGTH (how many tokens per sentence)
    Third dimension  = EMBEDDING SIZE (numbers representing each token)
    EMBEDDING SIZE  : Each word is converted into a list of 768 numbers 
      that together describe the meaning of that word 
      (like describing a person using their height, weight, age, etc., 
      but with 768 different attributes instead).

So (32, 128, 768) means:
    - 32 sentences being processed together
    - 128 tokens per sentence
    - 768 numbers representing each token

      
example : 
      
Batch of 3 sentences
[
    "I love pizza",
    "The cat sleeps",
    "Hello world today"
]

# Each sentence split into tokens (let's say 4 tokens each)
Note: !!! All sentences in a batch must have the same length, so shorter ones get padded.
[
    ["I", "love", "pizza", "[PAD]"],      # 4 tokens
    ["The", "cat", "sleeps", "[PAD]"],    # 4 tokens
    ["Hello", "world", "today", "!"]      # 4 tokens
]      

# The word "pizza" might become:
[0.2, -0.5, 0.8, 0.1, -0.3]  # 5 numbers (embedding size = 5)

Learning to read shapes quickly is an important skill!
""")
wait()

print("Code:")
show_code("""# Simulating a batch of text in an LLM
batch = torch.randn(32, 128, 768)
print(f"Batch size: {batch.shape[0]} sentences")
print(f"Sequence length: {batch.shape[1]} tokens")
print(f"Embedding size: {batch.shape[2]} dimensions")""")
print("\nOutput:")
batch = torch.randn(32, 128, 768)
print(f"    Batch size: {batch.shape[0]} sentences")
print(f"    Sequence length: {batch.shape[1]} tokens")
print(f"    Embedding size: {batch.shape[2]} dimensions")
wait()


# ============================================================================
# PART 3: CREATING TENSORS
# ============================================================================

print("PART 3: Creating Tensors")
print("-" * 40)
print("""
Now that you understand what tensors are, let's learn different ways
to create them. You'll use these methods all the time.

There are four main approaches:
    1. From existing data (lists, NumPy arrays)
    2. Filled with specific values (zeros, ones)
    3. Filled with random values
    4. As a sequence of numbers

Let's look at each one...
""")
wait()


print("METHOD 1: From Existing Data")
print("-" * 40)
print("""
When you have data in a Python list, use torch.tensor() to convert it.

This is probably the most straightforward way.
""")
wait()

print("Code:")
show_code("""my_list = [1, 2, 3, 4, 5]
tensor_from_list = torch.tensor(my_list)
print(tensor_from_list)""")
print("\nOutput:")
my_list = [1, 2, 3, 4, 5]
tensor_from_list = torch.tensor(my_list)
print(f"    {tensor_from_list}")
print("""
-->>>  The list [1, 2, 3, 4, 5] became a tensor.
""")
wait()

print("Nested lists become 2D tensors:")
print()
print("Code:")
show_code("""table = torch.tensor([[1, 2, 3],
                      [4, 5, 6]])
print(table)
print(f"Shape: {table.shape}")""")
print("\nOutput:")
table = torch.tensor([[1, 2, 3], [4, 5, 6]])
print(f"    {table}")
print(f"    Shape: {table.shape}")
wait()


print("METHOD 2: Specific Values (Zeros and Ones)")
print("-" * 40)
print("""
Often you need tensors filled with specific values:

    torch.zeros() = all zeros
    torch.ones()  = all ones
    
These are useful for:
    - Padding shorter sequences to match longer ones-(Fill empty spaces with zeros so all sentences are equal length)
    - Creating masks (we'll learn about these later)-Mark which positions are real (1) vs fake/padding (0)
    - Initializing accumulators -Start with zeros, then add values to them over time
""")
wait()

print("Code:")
show_code("""zeros = torch.zeros(2, 4)
print("Zeros:")
print(zeros)

ones = torch.ones(3, 3)
print("Ones:")
print(ones)""")
print("\nOutput:")
zeros = torch.zeros(2, 4)
print("    Zeros:")
print(f"    {zeros}")
ones = torch.ones(3, 3)
print("\n    Ones:")
print(f"    {ones}")
wait()


print("METHOD 3: Random Values")
print("-" * 40)
print("""
For neural networks, we need random starting values for weights.

Why random? If all weights started the same, all neurons would learn
the same thing. Random values give each neuron a different starting
point so they can specialize.

Two main options:
    torch.rand()  = random between 0 and 1 (uniform distribution)
       each number has the same chance.
      
    torch.randn() = random with mean=0 (normal/bell curve distribution)
      Numbers close to 0 are MORE likely. Numbers far from 0 are LESS likely.
""")
wait()

print("Code:")
show_code("""uniform = torch.rand(2, 3)
print("Uniform random [0, 1):")
print(uniform)

normal = torch.randn(2, 3)
print("Normal distribution (mean=0):")
print(normal)""")
print("\nOutput:")
uniform = torch.rand(2, 3)
print("    Uniform random [0, 1):")
print(f"    {uniform}")
normal = torch.randn(2, 3)
print("\n    Normal distribution (mean=0):")
print(f"    {normal}")
print("""
Notice that randn() can give negative values, while rand() cannot.
""")
wait()


print("METHOD 4: Sequences")
print("-" * 40)
print("""
Sometimes you need a sequence of numbers:

    torch.arange(start, end) = like Python's range()
    torch.arange(start, end, step) = with custom step size

This is useful for creating position indices, which we'll use
in positional encodings for transformers.
""")
wait()

print("Code:")
show_code("""sequence = torch.arange(0, 10)
print(f"0 to 9: {sequence}")

stepped = torch.arange(0, 20, 5)
print(f"0 to 19, step 5: {stepped}")""")
print("\nOutput:")
sequence = torch.arange(0, 10)
print(f"    0 to 9: {sequence}")
stepped = torch.arange(0, 20, 5)
print(f"    0 to 19, step 5: {stepped}")
wait()


# ============================================================================
# PART 4: DATA TYPES
# ============================================================================

print("PART 4: Data Types (dtype)")
print("-" * 40)
print("""
Every number in a tensor has a TYPE that determines:

    1. How much memory it uses
    2. How precise the number can be
    3. What range of values it can hold

The most common types:

    torch.float32 = decimal numbers, standard precision (default) (weight = 0.12345678)
    torch.float16 = decimal numbers, half precision (faster, less memory) (weight = 0.1234)
    torch.int64   = whole numbers (used for token IDs)
    torch.bool    = True/False values (used for masks)

Why does this matter? A large language model might have BILLIONS of
numbers. Using float16 instead of float32 cuts memory in half!
      NOTE : !!! Neural networks are surprisingly tolerant of small errors.

""")
wait()


print("PyTorch picks the type automatically based on your input:")
print()
print("Code:")
show_code("""integers = torch.tensor([1, 2, 3])
print(f"[1, 2, 3] -> dtype: {integers.dtype}")

decimals = torch.tensor([1.0, 2.0, 3.0])
print(f"[1.0, 2.0, 3.0] -> dtype: {decimals.dtype}")""")
print("\nOutput:")
integers = torch.tensor([1, 2, 3])
print(f"    [1, 2, 3] -> dtype: {integers.dtype}")
decimals = torch.tensor([1.0, 2.0, 3.0])
print(f"    [1.0, 2.0, 3.0] -> dtype: {decimals.dtype}")
print("""
Integers become int64, decimals become float32.
""")
wait()


print("You can convert between types:")
print()
print("Code:")
show_code("""original = torch.tensor([1, 2, 3])
print(f"Original: {original.dtype}")

as_float = original.float()
print(f"After .float(): {as_float.dtype}")

as_half = original.half()
print(f"After .half(): {as_half.dtype}")""")
print("\nOutput:")
original = torch.tensor([1, 2, 3])
print(f"    Original: {original.dtype}")
as_float = original.float()
print(f"    After .float(): {as_float.dtype}")
as_half = original.half()
print(f"    After .half(): {as_half.dtype}")
print("""
.float() converts to float32
.half() converts to float16 (half precision)
""")
wait()


# ============================================================================
# PART 5: DEVICE (CPU vs GPU)
# ============================================================================

print("PART 5: Device (CPU vs GPU)")
print("-" * 40)
print("""
When we create a tensor, the numbers have to be stored somewhere.
That "somewhere" is called the DEVICE.

Two main options:
    CPU = your computer's main processor and RAM
    GPU = your graphics card's processor and memory

Why does this matter?

CPUs have a few powerful cores (8-16 typically).
GPUs have THOUSANDS of smaller cores.

Neural networks do the same math on millions of numbers.
GPUs can do these calculations in parallel = MUCH faster.

Training that takes 1 week on CPU might take 1 day on GPU!
""")
wait()


print("Let's check your system:")
print()
print("Code:")
show_code("""print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")""")
print("\nOutput:")
print(f"    CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"    GPU: {torch.cuda.get_device_name(0)}")
else:
    print("    No GPU detected - you'll use CPU (that's fine for learning!)")
wait()


print("Tensors are on CPU by default:")
print()
print("Code:")
show_code("""cpu_tensor = torch.tensor([1, 2, 3])
print(f"Device: {cpu_tensor.device}")""")
print("\nOutput:")
cpu_tensor = torch.tensor([1, 2, 3])
print(f"    Device: {cpu_tensor.device}")
wait()


print("IMPORTANT RULE:")
print("-" * 40)
print("""
Tensors on different devices CANNOT interact directly!

If tensor A is on CPU and tensor B is on GPU:
    A + B  -->  ERROR!

You must move them to the same device first:
    A.to('cuda')  moves A to GPU
    B.to('cpu')   moves B to CPU

The best practice is to write code that works on any device:
""")
wait()

print("Code:")
show_code("""# This line picks GPU if available, otherwise CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Create tensor on the right device
tensor = torch.randn(3, 3, device=device)
print(f"Tensor is on: {tensor.device}")""")
print("\nOutput:")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"    Using device: {device}")
tensor = torch.randn(3, 3, device=device)
print(f"    Tensor is on: {tensor.device}")
print("""
This pattern makes your code work on any computer!
""")
wait()


# ============================================================================
# PART 6: PUTTING IT ALL TOGETHER - LLM EXAMPLE
# ============================================================================

print("PART 6: Tensors in Language Models")
print("-" * 40)
print("""
Let's see how all these concepts come together in a real scenario.

When an LLM processes text, here's what happens:

    "The cat sat on the mat"
           |
           v
    TOKENIZER splits into tokens
           |
           v  
    [101, 1996, 4937, 2068, 2006, 1996, 13523, 102]  (token IDs)
           |
           v
    EMBEDDING TABLE looks up vectors for each ID
           |
           v
    [[0.1, 0.2, ...], [0.3, 0.4, ...], ...]  (embeddings)

Let's implement this step by step...
""")
wait()


print("STEP 1: Create a Vocabulary")
print("-" * 40)
print("""
A vocabulary maps words to numbers (IDs).
Every unique word gets a unique number.
""")
wait()

print("Code:")
show_code("""vocab = {
    "[PAD]": 0,   # Padding
    "[UNK]": 1,   # Unknown words
    "the": 2,
    "cat": 3,
    "sat": 4,
    "on": 5,
    "mat": 6,
}
print("Vocabulary:")
for word, idx in vocab.items():
    print(f"  '{word}' -> {idx}")""")
print("\nOutput:")
vocab = {
    "[PAD]": 0,
    "[UNK]": 1,
    "the": 2,
    "cat": 3,
    "sat": 4,
    "on": 5,
    "mat": 6,
}
print("    Vocabulary:")
for word, idx in vocab.items():
    print(f"      '{word}' -> {idx}")
wait()


print("STEP 2: Create an Embedding Table")
print("-" * 40)
print("""
The embedding table is a 2D tensor where:
    - Each ROW is one word from the vocabulary
    - Each row contains that word's EMBEDDING (a vector of numbers)

The embedding captures the "meaning" of the word in numerical form.
In real models, these are learned during training.
For now, we'll use random values.
""")
wait()

print("Code:")
show_code("""vocab_size = len(vocab)  # 7 words
embed_dim = 4            # 4 numbers per word (small for demo)

torch.manual_seed(42)    # For reproducibility
embedding_table = torch.randn(vocab_size, embed_dim)

print(f"Embedding table shape: {embedding_table.shape}")
print(f"This is: {vocab_size} words x {embed_dim} dimensions")
print()
print("Each word's embedding:")
for word, idx in vocab.items():
    print(f"  '{word}': {embedding_table[idx].tolist()}")""")
print("\nOutput:")
vocab_size = len(vocab)
embed_dim = 4
torch.manual_seed(42)
embedding_table = torch.randn(vocab_size, embed_dim)
print(f"    Embedding table shape: {embedding_table.shape}")
print(f"    This is: {vocab_size} words x {embed_dim} dimensions")
print()
print("    Each word's embedding:")
for word, idx in vocab.items():
    emb = embedding_table[idx].tolist()
    emb_str = [f"{x:.2f}" for x in emb]
    print(f"      '{word}': {emb_str}")
wait()


print("STEP 3: Convert a Sentence to Token IDs")
print("-" * 40)
print("""
Now let's take a sentence and convert it to numbers.
""")
wait()

print("Code:")
show_code("""sentence = "the cat sat on the mat"
words = sentence.split()
print(f"Sentence: '{sentence}'")
print(f"Words: {words}")

token_ids = [vocab[word] for word in words]
token_ids_tensor = torch.tensor(token_ids)
print(f"Token IDs: {token_ids_tensor}")""")
print("\nOutput:")
sentence = "the cat sat on the mat"
words = sentence.split()
print(f"    Sentence: '{sentence}'")
print(f"    Words: {words}")
token_ids = [vocab[word] for word in words]
token_ids_tensor = torch.tensor(token_ids)
print(f"    Token IDs: {token_ids_tensor}")
wait()


print("STEP 4: Look Up Embeddings")
print("-" * 40)
print("""
This is the magic moment!

To get the embedding for a word, we just use its ID as an index
into the embedding table. It's as simple as:

    embedding = embedding_table[token_id]

Let's get embeddings for our whole sentence:
""")
wait()

print("Code:")
show_code("""sentence_embeddings = embedding_table[token_ids_tensor]
print(f"Input: {token_ids_tensor}")
print(f"Output shape: {sentence_embeddings.shape}")
print(f"This is: {len(words)} words x {embed_dim} dimensions")""")
print("\nOutput:")
sentence_embeddings = embedding_table[token_ids_tensor]
print(f"    Input: {token_ids_tensor}")
print(f"    Output shape: {sentence_embeddings.shape}")
print(f"    This is: {len(words)} words x {embed_dim} dimensions")
wait()


print("STEP 5: Verify Same Words Get Same Embeddings")
print("-" * 40)
print("""
The word "the" appears twice in our sentence (positions 0 and 4).
Both should get the SAME embedding, since they're the same word.
""")
wait()

print("Code:")
show_code("""print("'the' at position 0:", sentence_embeddings[0])
print("'the' at position 4:", sentence_embeddings[4])
print(f"Are they equal? {torch.equal(sentence_embeddings[0], sentence_embeddings[4])}")""")
print("\nOutput:")
emb0 = [f"{x:.2f}" for x in sentence_embeddings[0].tolist()]
emb4 = [f"{x:.2f}" for x in sentence_embeddings[4].tolist()]
print(f"    'the' at position 0: {emb0}")
print(f"    'the' at position 4: {emb4}")
print(f"    Are they equal? {torch.equal(sentence_embeddings[0], sentence_embeddings[4])}")
print("""
Yes! Same word = same embedding. This is fundamental to how
language models work.
""")
wait()


# ============================================================================
# SUMMARY
# ============================================================================

print("=" * 60)
print("   SUMMARY")
print("=" * 60)
print("""

      Part 1 of the lesson is finished... 

KEY CONCEPTS:

1. TENSORS are containers for numbers
   - 0D = scalar (single number)
   - 1D = vector (list)
   - 2D = matrix (table)
   - 3D+ = used everywhere in deep learning

2. SHAPE tells you the structure
   - Always check shapes when debugging!
   - LLM convention: (batch, sequence_length, embedding_dim)

3. DTYPE determines precision
   - float32 = standard training
   - float16 = faster, less memory
   - int64 = for indices/IDs

4. DEVICE is where data lives
   - CPU = default, always available
   - GPU = faster, needs CUDA
   - Must match for operations!

5. EMBEDDING is how LLMs represent words
   - Token ID -> index into embedding table
   - Same word = same embedding

NEXT sesions:
   we will learn about:
   - Matrix multiplication
   - Reshaping tensors
   - Broadcasting and so on
""")
wait()


print("=" * 60)
print("   PRACTICE EXERCISES")
print("=" * 60)
print("""
Try these on your own:

1. Create a tensor of shape (4, 3) filled with zeros

2. Create a tensor with random values, shape (2, 5)

3. Using our vocabulary and embedding_table from above:
   - Get the embedding for "cat"
   - Get the embedding for "mat"
   - Are they similar or different?

4. Create a batch of 2 sentences:
   - "the cat"
   - "the mat"
   And get embeddings for both.
   Hint: You'll need padding!

Take your time. Understanding these basics will make everything
else in this course much easier.
""")

print("\n" + "=" * 60)
print("   END OF LESSON 1")
print("=" * 60)

