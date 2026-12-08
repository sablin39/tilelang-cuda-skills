<a id="abstracting-abi"></a>
<a id="id105"></a>

# 7. Abstracting the ABI

Rather than expose details of a particular calling convention, stack layout, and Application Binary Interface (ABI), PTX provides a slightly higher-level abstraction and supports multiple ABI implementations. In this section, we describe the features of PTX needed to achieve this hiding of the ABI. These include syntax for function definitions, function calls, parameter passing, and memory allocated on the stack (`alloca`).


Refer to _PTX Writers Guide to Interoperability_ for details on generating PTX compliant with Application Binary Interface (ABI) for the CUDA® architecture.
