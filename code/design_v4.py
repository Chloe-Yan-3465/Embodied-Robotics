"""All snapshots in the last two thirds require a full 90-episode evaluation."""
def schedule(mode):
    if mode=='D':
        return 60000,1500,[5000,10000],list(range(20000,60001,5000))
    if mode=='B':
        # First validation after 20000/3, and preserve every old even snapshot.
        return 20000,500,[2000,5000],[7000,*range(8000,20001,2000)]
    if mode in ('A','C'):
        # Keep the existing 15k milestone even though it falls between grid points.
        return 30000,750,[2000,5000],sorted([15000,*range(10000,30001,2000)])
    raise ValueError(mode)

def full_steps(total,saved,best_step):
    return sorted({s for s in saved if 3*s>=total}|{best_step})
