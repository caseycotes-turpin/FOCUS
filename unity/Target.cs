using System.Collections;
using UnityEngine;

/// <summary>
/// A task target (tag: "stimuli"). It always faces the participant and is destroyed
/// automatically after its display window, whether or not it was hit.
/// </summary>
public class Target : MonoBehaviour
{
    [Tooltip("The participant's head / camera transform.")]
    public Transform player;

    [Tooltip("Time (s) before the target disappears.")]
    public float lifetime = 3f;

    void Start()
    {
        StartCoroutine(DestroyAfterLifetime());
    }

    void Update()
    {
        if (player != null) transform.LookAt(player);
        else Debug.LogWarning("Target: no player assigned.");
    }

    private IEnumerator DestroyAfterLifetime()
    {
        yield return new WaitForSeconds(lifetime);
        Destroy(gameObject);
        Debug.Log("Target destroyed");
    }
}
