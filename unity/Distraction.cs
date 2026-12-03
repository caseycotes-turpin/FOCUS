using UnityEngine;

/// <summary>
/// A distractor object (tag: "distraction"). It always faces the participant.
/// </summary>
public class Distraction : MonoBehaviour
{
    [Tooltip("The participant's head / camera transform.")]
    public Transform player;

    void Update()
    {
        if (player != null) transform.LookAt(player);
        else Debug.LogWarning("Distraction: no player assigned.");
    }
}
