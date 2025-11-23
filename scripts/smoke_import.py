# Simple smoke script that avoids importing app.main (which loads checkpoints at import)
# Tests that the model factory alias and the new weights-only loader are reachable.

from helper_lib.model import get_model
from helper_lib.checkpoints import load_ebm_weights_only

if __name__ == "__main__":
    m = get_model("ebm")
    print("get_model('ebm') ->", type(m))
    print("load_ebm_weights_only ->", load_ebm_weights_only)
